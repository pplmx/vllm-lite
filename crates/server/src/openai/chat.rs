//! `OpenAI` Chat Completions endpoint: `POST /v1/chat/completions`.
//!
//! Handles both unary and SSE-streaming responses. Validates the
//! request against the `OpenAI` schema, tokenises the messages through
//! the chat template, and dispatches to the engine. See
//! `types.rs` for request/response shapes.
#![allow(clippy::module_name_repetitions)]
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

use super::chat_template::{self, ChatTemplate};
use super::json::OpenaiJson;
use super::sampling_validation::{
    validate_chat_request_fields, validate_model_conformance, validate_sampling_params,
};
use super::types::{
    ChatChoice, ChatChoiceLogprobs, ChatChunk, ChatChunkChoice, ChatLogprob, ChatMessage,
    ChatRequest, ChatResponse, ErrorResponse, Usage,
};
use crate::ApiState;
use crate::security::correlation::CorrelationId;

/// Bound on the engine's `seq_id` round-trip.
///
/// The engine assigns the id synchronously in its run loop, so this resolves
/// immediately in the normal case. A wedged engine (long forward before it
/// drains the mailbox) would otherwise hang the handler forever — the
/// streaming paths have always bounded it; the non-streaming paths must too.
pub(crate) const SEQ_ID_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

fn should_skip_token_text(tokenizer: &vllm_model::tokenizer::Tokenizer, text: &str) -> bool {
    text.is_empty() || tokenizer.is_special_token(text)
}

fn clean_completion_text(tokenizer: &vllm_model::tokenizer::Tokenizer, text: &str) -> String {
    tokenizer.clean_special_tokens(text)
}

/// Extract the bare [`vllm_traits::TokenId`] sequence from a `Vec<SampledToken>`.
/// Used when passing per-token data to the tokenizer (which only
/// understands `&[u32]`); the `logprob` + `top_logprobs` fields are
/// preserved separately for the `ChatChoice::logprobs` rendering.
fn token_ids(sampled: &[vllm_traits::SampledToken]) -> Vec<vllm_traits::TokenId> {
    sampled.iter().map(|s| s.token).collect()
}

/// True iff any token in the engine's `SampledToken` stream carries a
/// **placeholder** logprob — a token whose logprob was never computed.
///
/// This is now a degenerate-input guard rather than the speculative-decoding
/// path it was originally written for. `verify_draft_tokens_logits` used to
/// emit accepted drafts as `logprob = NEG_INFINITY` on the theory that a real
/// value "would require re-running the target forward pass"; it does not —
/// the verification pass already has those logits, and the sampler that
/// decides accept/reject already returns the logprob. Accepted drafts now
/// carry their real value, so a client asking for `logprobs` gets them
/// instead of a wholesale suppression. The remaining producer is the
/// degenerate "target returned no logits" arm, where there is genuinely no
/// distribution to report.
///
/// The marker is a **non-finite logprob** — real sampled logprobs are
/// always finite (log-softmax output), so `-INFINITY` cannot collide
/// with genuine (or mock-engine) sampled output. This is what makes the
/// suppression reliable: an earlier `logprob == 0.0` marker collided
/// with the test mock engine's placeholder `SampledToken`s (also `0.0`,
/// empty top-logprobs), wrongly suppressing legitimate logprobs.
///
/// The engine-side contract (documented on
/// `crate::engine::Engine::step_speculative_inner`) is that the HTTP
/// layer detects these placeholders and **suppresses** `logprobs`
/// output for any sequence containing one — emitting a fabricated
/// value would mislead clients. See the `ChatChoice::logprobs`
/// suppression in [`build_chat_choice_logprobs`] and the completions
/// twin.
pub(super) fn contains_speculative_placeholder(sampled: &[vllm_traits::SampledToken]) -> bool {
    sampled
        .iter()
        .any(|s| !s.logprob.is_finite() && s.top_logprobs.is_empty())
}

/// Build the `ChatChoiceLogprobs` payload (P36 v0.3 wire-type
/// follow-up engine wire-through) from the engine's per-token
/// `SampledToken` stream. Returns `None` when the request did not
/// ask for logprobs (`req.logprobs != Some(true)`).
///
/// The `tokenizer` is used to decode each `TokenId` to its UTF-8
/// string form (`ChatLogprob::token`) and the matching byte
/// representation (`ChatLogprob::bytes`). Special tokens are kept
/// verbatim — the chat endpoint renders them in the response logprobs
/// exactly as they appear (callers can post-filter if needed).
///
/// When `req.top_logprobs.is_none()` the per-entry `top_logprobs`
/// sub-field is `None` (`OpenAI`'s spec: only include it when the
/// request asked). When `req.top_logprobs = Some(0)` the sub-field
/// is `Some(vec![])` per token (request asked for top-K but capped
/// to zero).
///
/// Returns `None` (suppressed) when the stream contains a
/// speculative-accepted draft placeholder — see
/// [`contains_speculative_placeholder`] for the rationale.
fn build_chat_choice_logprobs(
    tokenizer: &vllm_model::tokenizer::Tokenizer,
    sampled: &[vllm_traits::SampledToken],
    req_logprobs: Option<bool>,
    req_top_logprobs: Option<u32>,
) -> Option<ChatChoiceLogprobs> {
    if req_logprobs != Some(true) {
        return None;
    }
    // Defensive: a token whose logprob was never computed is marked with a
    // non-finite value. `verify_draft_tokens_logits` no longer emits such a
    // marker for speculative-accepted drafts (they carry the real logprob
    // now), so this should not fire on the normal path — it remains for the
    // degenerate "target produced no logits" arm, where suppressing is still
    // better than reporting a fabricated number.
    if contains_speculative_placeholder(sampled) {
        return None;
    }
    let include_top = req_top_logprobs.is_some_and(|n| n > 0);
    let content: Vec<ChatLogprob> = sampled
        .iter()
        .map(|s| {
            let token_text = tokenizer.decode(&[s.token]);
            let bytes = Some(token_text.as_bytes().to_vec());
            let top = if include_top && !s.top_logprobs.is_empty() {
                Some(
                    s.top_logprobs
                        .iter()
                        .map(|&(tok, lp)| ChatLogprob {
                            token: tokenizer.decode(&[tok]),
                            logprob: lp,
                            bytes: Some(tokenizer.decode(&[tok]).into_bytes()),
                            top_logprobs: None,
                        })
                        .collect(),
                )
            } else if include_top {
                Some(Vec::new())
            } else {
                None
            };
            ChatLogprob {
                token: token_text,
                logprob: s.logprob,
                bytes,
                top_logprobs: top,
            }
        })
        .collect();
    Some(ChatChoiceLogprobs { content })
}

/// Build a single [`ChatChoice`] from one candidate's
/// `Vec<SampledToken>` + `FinishReason` (P39 v0.x wire-type follow-up
/// — engine wire-through helper for `n`). Used by
/// [`run_n_parallel_chat`] to assemble N choices after the
/// per-candidate join; extracted as a pure function so the unit
/// tests can pin the per-candidate assembly contract (index
/// mapping, `finish_reason` string, role/content split) without
/// needing a live engine channel.
///
/// **Pure-function contract (what the unit tests pin):**
/// - `index` is forwarded verbatim as `i32` (matches `OpenAI`'s
///   `n > 1` convention).
/// - `message.role` is always `"assistant"`.
/// - `message.content` is the decoded + special-token-stripped
///   continuation (same `clean_completion_text` call the single-
///   shot path uses).
/// - `finish_reason` maps `FinishReason::Length → "length"`,
///   `FinishReason::Stop | Cancelled → "stop"` (the same mapping
///   [`handle_chat`] uses — keeps chat + chat-n consistent).
/// - `logprobs` is built via [`build_chat_choice_logprobs`] when
///   the request asked for `logprobs = Some(true)`; otherwise
///   `None` (matches the `OpenAI` spec: omit the field when the
///   caller didn't ask).
fn build_chat_choice(
    tokenizer: &vllm_model::tokenizer::Tokenizer,
    tokens: &[vllm_traits::SampledToken],
    finish_reason: vllm_traits::FinishReason,
    index: i32,
    req_logprobs: Option<bool>,
    req_top_logprobs: Option<u32>,
) -> ChatChoice {
    let raw_decode = tokenizer.decode(&token_ids(tokens));
    let completion_text = clean_completion_text(tokenizer, &raw_decode);
    let finish_reason_string = match finish_reason {
        vllm_traits::FinishReason::Length => "length",
        vllm_traits::FinishReason::Stop | vllm_traits::FinishReason::Cancelled => "stop",
    };
    ChatChoice {
        index,
        message: ChatMessage {
            role: "assistant".to_string(),
            content: completion_text,
            name: None,
        },
        finish_reason: Some(finish_reason_string.to_string()),
        logprobs: build_chat_choice_logprobs(tokenizer, tokens, req_logprobs, req_top_logprobs),
    }
}

/// Build a model-ready prompt string from a list of chat `messages`, using
/// the architecture-appropriate [`ChatTemplate`] (`ChatML`, Llama-2, etc.).
///
/// Thin wrapper around `super::chat_template::build_prompt` exposed at the
/// `openai::chat` module path so handlers can use it without naming the
/// template submodule.
#[must_use]
pub fn build_prompt_from_messages(template: ChatTemplate, messages: &[ChatMessage]) -> String {
    chat_template::build_prompt(template, messages)
}

pub(crate) fn validate_chat_request(
    req: &ChatRequest,
) -> Result<(), (axum::http::StatusCode, Json<ErrorResponse>)> {
    // The four OpenAI roles the chat templates render (see the loop
    // below).
    const VALID_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

    if req.model.is_empty() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "model is required",
                "invalid_request_error",
            )),
        ));
    }
    if req.messages.is_empty() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "messages is required",
                "invalid_request_error",
            )),
        ));
    }

    // validate every message at the boundary.
    //
    // Empty content mirrors the sync completions empty-prompt contract
    // (`req.prompt.is_empty()` -> 400); an empty message would otherwise
    // render a template with an empty assistant turn and return a clean 200.
    //
    // Role is a free `String` today and every chat template silently drops
    // any role outside {system, user, assistant, tool} (`_ => {}` in
    // chat_template.rs). An unknown / misspelled role is therefore silent
    // data loss wrapped in a 200 OK — reject it here so nothing is silently
    // omitted from the rendered prompt (and no arbitrary text is injected
    // into the role position of the prompt shape). Whitespace-padded or
    // case-mangled variants of the four OpenAI roles are also rejected.
    for msg in &req.messages {
        // whitespace-only parity with embeddings — a content
        // of only spaces would render an all-blank turn onto the template.
        if msg.content.trim().is_empty() {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(
                    "message content must not be empty or whitespace-only",
                    "invalid_request_error",
                )),
            ));
        }
        if !VALID_ROLES.contains(&msg.role.as_str()) {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(
                    "message role must be one of: system, user, assistant, tool",
                    "invalid_request_error",
                )),
            ));
        }
    }

    Ok(())
}

/// Forward `OpenAI` chat request fields into the engine's `SamplingParams`.
///
/// This is the chat-endpoint counterpart to `populate_completion_sampling_params`
/// in `completions.rs` — the single authoritative point for the `OpenAI` →
/// `SamplingParams` mapping on the `/v1/chat/completions` path. All three
/// call sites (`handle_chat`, `spawn_chat_n_candidate`,
/// `spawn_chat_n_streaming_candidate`) delegate here so the field set stays
/// in sync.
///
/// `stop_token_sequences` is pre-tokenized by the caller (needs
/// `state.tokenizer`) — this keeps the populator pure and testable without
/// a tokenizer dependency.
fn populate_chat_sampling_params(
    request: &mut vllm_core::types::Request,
    req: &ChatRequest,
    stop_token_sequences: Option<Vec<Vec<vllm_traits::TokenId>>>,
    candidate_index: usize,
) {
    if let Some(temp) = req.temperature {
        request.sampling_params.temperature = temp;
    }
    if let Some(top_p) = req.top_p {
        request.sampling_params.top_p = top_p;
    }
    // frequency_penalty → repeat_penalty (sign-aware engine, P29).
    // See handle_chat docs for the full rationale on the 1e-3 floor.
    if let Some(fp) = req.frequency_penalty {
        request.sampling_params.repeat_penalty = (1.0 + fp).max(1e-3);
    }
    if let Some(pp) = req.presence_penalty {
        request.sampling_params.presence_penalty = pp;
    }
    if let Some(ref lb) = req.logit_bias {
        request.sampling_params.logit_bias = Some(lb.clone());
    }
    // P39 per-candidate seed derivation. candidate_index = 0 is the
    // identity, so the single-shot path gets the pre-P39 `seed as u64`
    // behaviour.
    request.sampling_params.seed =
        super::completions::per_candidate_seed(req.seed, candidate_index);
    request.sampling_params.top_logprobs = req.top_logprobs;
    request.sampling_params.stop_token_sequences = stop_token_sequences;
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod populate_tests {
    use super::*;

    fn base_chat_request() -> ChatRequest {
        ChatRequest {
            stream_options: None,
            model: "test-model".to_string(),
            messages: vec![],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            n: None,
            stop: None,
            user: None,
            response_format: None,
            seed: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            tools: None,
            tool_choice: None,
        }
    }

    #[test]
    fn test_populate_chat_sampling_params_forwards_all_fields() {
        let mut request = vllm_core::types::Request::new(0, vec![], 100);
        let mut req = base_chat_request();
        req.temperature = Some(0.7);
        req.top_p = Some(0.9);
        req.frequency_penalty = Some(0.5);
        req.presence_penalty = Some(0.3);
        req.logit_bias = Some(std::collections::HashMap::from([(1, 2.0)]));
        req.seed = Some(42);
        req.top_logprobs = Some(5);
        let stop_seqs: Vec<Vec<vllm_traits::TokenId>> = vec![vec![1, 2, 3]];

        populate_chat_sampling_params(&mut request, &req, Some(stop_seqs.clone()), 0);

        assert_eq!(request.sampling_params.temperature, 0.7);
        assert_eq!(request.sampling_params.top_p, 0.9);
        assert_eq!(request.sampling_params.repeat_penalty, 1.5);
        assert_eq!(request.sampling_params.presence_penalty, 0.3);
        assert!(request.sampling_params.logit_bias.is_some());
        assert_eq!(
            request.sampling_params.logit_bias.as_ref().unwrap().len(),
            1
        );
        assert_eq!(request.sampling_params.seed, Some(42));
        assert_eq!(request.sampling_params.top_logprobs, Some(5));
        assert_eq!(
            request.sampling_params.stop_token_sequences,
            Some(stop_seqs)
        );
    }

    #[test]
    fn test_populate_chat_sampling_params_none_overrides() {
        // When fields are None, the request's defaults should be preserved
        // (the populator uses `if let Some(...)` for each field).
        let mut request = vllm_core::types::Request::new(0, vec![], 100);
        let req = base_chat_request();

        populate_chat_sampling_params(&mut request, &req, None, 0);

        // Seed should be None (no override), and stop_token_sequences should be None.
        assert_eq!(request.sampling_params.seed, None);
        assert_eq!(request.sampling_params.stop_token_sequences, None);
    }

    #[test]
    fn test_populate_chat_sampling_params_negative_frequency_penalty_floored() {
        let mut request = vllm_core::types::Request::new(0, vec![], 100);
        let mut req = base_chat_request();
        req.frequency_penalty = Some(-2.0); // 1.0 + (-2.0) = -1.0, floored to 1e-3

        populate_chat_sampling_params(&mut request, &req, None, 0);

        assert!((request.sampling_params.repeat_penalty - 1e-3).abs() < 1e-10);
    }

    #[test]
    fn test_populate_chat_sampling_params_per_candidate_seed() {
        let mut request = vllm_core::types::Request::new(0, vec![], 100);
        let mut req = base_chat_request();
        req.seed = Some(100);

        // candidate_index = 0 → seed is unchanged (identity for wrapping_add)
        populate_chat_sampling_params(&mut request, &req, None, 0);
        assert_eq!(request.sampling_params.seed, Some(100));

        // candidate_index = 1 → seed = 100 + 1 = 101
        populate_chat_sampling_params(&mut request, &req, None, 1);
        assert_eq!(request.sampling_params.seed, Some(101));
    }
}

/// Result of tokenizing chat stop sequences — shared across all chat spawn
/// paths to keep return types consistent and avoid `type_complexity` warnings.
pub(crate) type TokenizedStopResult =
    Result<Option<Vec<Vec<vllm_traits::TokenId>>>, (axum::http::StatusCode, Json<ErrorResponse>)>;

/// Tokenize `req.stop` sequences for the chat path.
///
/// Rejects the request with `400 Bad Request` when *all* stop sequences
/// tokenize to zero tokens, surfacing the user error explicitly. The
/// completions twin (`completions::tokenize_stop_sequences`) rejects the
/// same input identically (parity), so the two endpoints no
/// longer diverge on a degenerate stop set.
///
/// Shared by `handle_chat`, `spawn_chat_n_candidate`, and
/// `spawn_chat_n_streaming_candidate` to guarantee identical stop-sequence
/// handling across all chat spawn paths.
pub(crate) fn tokenize_chat_stop_sequences(
    stop: Option<&Vec<String>>,
    tokenizer: &vllm_model::tokenizer::Tokenizer,
) -> TokenizedStopResult {
    let Some(stop) = stop else {
        return Ok(None);
    };
    if stop.is_empty() {
        return Ok(None);
    }
    let tokenized: Vec<Vec<vllm_traits::TokenId>> = stop
        .iter()
        .map(|s| tokenizer.encode(s))
        .filter(|toks| !toks.is_empty())
        .collect();
    if tokenized.is_empty() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "stop sequences tokenize to zero tokens (no tokenizable content)",
                "invalid_request_error",
            )),
        ));
    }
    Ok(Some(tokenized))
}

/// Reject requests whose `prompt_tokens_len + max_tokens` exceeds the
/// model's context length (`state.max_model_len`).
///
/// Emits the OpenAI-standard `context_length_exceeded` code so clients can
/// detect the failure and split the request. Without this gate, an oversize
/// prompt exhausts KV blocks before application-level validation runs.
///
/// Shared by all chat spawn paths to guarantee identical context-length
/// enforcement. Also usable from `completions` (same gate, same error code).
/// Hard ceiling on `max_tokens` when no context length is known — the model
/// declares no `max_position_embeddings` and no `--max-model-len` was given.
///
/// Without any bound, a request like `max_tokens = i64::MAX` against such a
/// model passes every validator (`max_tokens >= 1`, and the context gate is
/// skipped) and the engine then grows the sequence's token list by one entry
/// per decode step forever with no stop/EOS — holding the single scheduler
/// thread and pinning RAM until the process OOMs. This ceiling
/// bounds the worst-case scheduler burn and `seq.tokens` growth per request.
/// Operators who genuinely need longer generations set `--max-model-len`.
const DEFAULT_MAX_GENERATION_TOKENS: usize = 8192;

pub(crate) fn check_context_length(
    prompt_tokens_len: usize,
    max_tokens: usize,
    max_model_len: Option<usize>,
) -> Result<(), (axum::http::StatusCode, Json<ErrorResponse>)> {
    let Some(max_model_len) = max_model_len else {
        if max_tokens > DEFAULT_MAX_GENERATION_TOKENS {
            let message = format!(
                "max_tokens ({max_tokens}) exceeds the server's default generation \
                 ceiling ({DEFAULT_MAX_GENERATION_TOKENS}); no model context length is \
                 configured (set --max-model-len to raise it)"
            );
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                Json(ErrorResponse::with_code(
                    &message,
                    "invalid_request_error",
                    "context_length_exceeded",
                )),
            ));
        }
        return Ok(());
    };
    let total_max = prompt_tokens_len + max_tokens;
    if total_max > max_model_len {
        let message = format!(
            "prompt_tokens ({prompt_tokens_len}) + max_tokens ({max_tokens}) \
             = {total_max} exceeds the model's context length ({max_model_len})"
        );
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::with_code(
                &message,
                "invalid_request_error",
                "context_length_exceeded",
            )),
        ));
    }
    Ok(())
}

/// Map an engine mailbox `TrySendError` to the appropriate
/// `(StatusCode, Json<ErrorResponse>)` pair.
///
/// `Full` → `503 engine_overloaded` (mailbox saturated, fail fast).
/// `Closed` → `503 engine_unavailable` (engine has shut down).
///
/// Shared by all chat spawn paths to guarantee identical error
/// mapping without duplicating the match closure at each call site.
///
/// emits a `warn!` for every rejection (this is the single
/// funnel all nine call sites flow through, so one log covers chat,
/// completions, embeddings, and batch uniformly). Pre-fix these were
/// fully silent — when the mailbox saturated, clients got 503s while the
/// operator saw no log line and no metric, and the failure was invisible
/// at the boundary (`/health/ready` only flips at ≥90% fill and never
/// records rejections). The message distinguishes the two failure modes
/// so an operator can tell "engine overloaded" (transient backpressure,
/// retryable) from "engine unavailable" (engine shut down, likely fatal).
pub(crate) fn map_engine_send_error(
    e: &tokio::sync::mpsc::error::TrySendError<vllm_core::types::EngineMessage>,
) -> (axum::http::StatusCode, Json<ErrorResponse>) {
    match e {
        tokio::sync::mpsc::error::TrySendError::Full(_) => {
            tracing::warn!(
                "engine mailbox full: request rejected with 503 engine_overloaded \
                 (client should retry with backoff)"
            );
            engine_overloaded_error()
        }
        tokio::sync::mpsc::error::TrySendError::Closed(_) => {
            tracing::warn!(
                "engine mailbox closed: engine is shutting down or unavailable; \
                 request rejected with 503 engine_unavailable"
            );
            engine_unavailable_error()
        }
    }
}

async fn handle_chat(
    state: &ApiState,
    correlation_id: &str,
    req: ChatRequest,
) -> Result<ChatResponse, (axum::http::StatusCode, Json<ErrorResponse>)> {
    let start = std::time::Instant::now();
    let request_id = format!(
        "req_{}",
        uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
    );

    if let Err((status, err_resp)) = validate_chat_request(&req) {
        tracing::warn!(
            request_id = %request_id,
            status = %status,
            error = %err_resp.error.message,
            "Request validation failed"
        );
        return Err((status, err_resp));
    }

    let template = ChatTemplate::for_architecture(state.architecture);
    let prompt = build_prompt_from_messages(template, &req.messages);
    let prompt_tokens = state.tokenizer.encode(&prompt);
    let prompt_tokens_len = prompt_tokens.len();

    tracing::info!(
        request_id = %request_id,
        model = %req.model,
        user = ?req.user,
        response_format = ?req.response_format,
        seed = ?req.seed,
        frequency_penalty = ?req.frequency_penalty,
        presence_penalty = ?req.presence_penalty,
        logit_bias_len = ?req.logit_bias.as_ref().map(std::collections::HashMap::len),
        logprobs = ?req.logprobs,
        top_logprobs = ?req.top_logprobs,
        prompt_tokens = prompt_tokens_len,
        "Request started"
    );
    let max_tokens = usize::try_from(req.max_tokens.unwrap_or(100)).unwrap_or(100);

    // Production-readiness §4: reject oversize prompts that would
    // exhaust KV blocks before application-level validation runs.
    check_context_length(prompt_tokens_len, max_tokens, state.max_model_len)?;

    // `max_tokens` is the upper bound on *generated* tokens — pass it
    // directly to the engine (no `prompt_tokens.len()` offset needed).
    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38: tokenize stop sequences at the HTTP boundary (shared helper —
    // identical semantics across all chat spawn paths).
    let stop_token_sequences = tokenize_chat_stop_sequences(req.stop.as_ref(), &state.tokenizer)?;

    // Forward all sampling params via the shared populator. This is
    // the single authoritative point for the OpenAI → SamplingParams
    // mapping on the chat path (see `populate_chat_sampling_params`
    // docs for field-level semantics, including the P29
    // frequency_penalty → repeat_penalty mapping and the 1e-3 floor).
    populate_chat_sampling_params(&mut request, &req, stop_token_sequences, 0);

    // Reject sampling parameters the engine cannot honour (currently
    // beam_width > 1) BEFORE enqueuing — see `sampling_validation`.
    validate_sampling_params(&request.sampling_params)?;

    let (response_tx, mut response_rx) = mpsc::channel(64);
    // API-01 finish_reason propagation: the engine sends a
    // [`FinishReason`] through this oneshot just before it drops the
    // token response channel, so we can emit the OpenAI-correct
    // `finish_reason` (e.g. `"length"` when the sequence hit
    // `max_tokens`, instead of the pre-fix hardcoded `"stop"`).
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();
    // Learn the seq_id so a client that gives up can release the sequence.
    // The non-streaming handler awaits the whole token loop; if axum drops
    // this future (client closed the connection while waiting for JSON) the
    // guard below tells the engine to stop instead of letting it generate to
    // `max_tokens` for nobody.
    let (seq_id_tx, seq_id_rx) = tokio::sync::oneshot::channel();

    // REL-01 (technical due diligence): use `try_send` so a full
    // engine mailbox fails fast with `503 engine_overloaded`
    // instead of blocking on capacity. Distinguishes two failure
    // modes:
    //   - `Full`:   mailbox is saturated → 503 `engine_overloaded`
    //   - `Closed`: engine has shut down → 503 `engine_unavailable`
    // Built BEFORE the request is enqueued: once the engine owns the
    // sequence, any drop of this future — including one during the
    // `seq_id_rx.await` handshake — must release it. `disarm()` on the normal
    // path turns the guard into a no-op; `seq_id == 0` (a rejected admission)
    // is skipped by the guard itself.
    let cancel_guard = CancelOnDrop {
        engine_tx: state.engine_tx.clone(),
        seq_id: std::sync::atomic::AtomicU64::new(0),
        fired: std::sync::atomic::AtomicBool::new(false),
        request_id: correlation_id.to_string(),
    };

    state
        .engine_tx
        .try_send(vllm_core::types::EngineMessage::AddRequest {
            request: Box::new(request),
            response_tx,
            seq_id_tx: Some(seq_id_tx),
            finish_reason_tx: Some(finish_reason_tx),
            // Production-readiness §6: forward the correlation id
            // so the engine run loop's `tracing::info_span!` can
            // attach it to every synchronous log line in
            // `add_request` and its callees (scheduler admission,
            // KV allocation, prefix-cache lookup).
            request_id: Some(correlation_id.to_string()),
        })
        .map_err(|e| map_engine_send_error(&e))?;

    // Bounded like the streaming path: a wedged engine must fail the request
    // (503 engine_unavailable) rather than park this handler forever.
    match tokio::time::timeout(SEQ_ID_TIMEOUT, seq_id_rx).await {
        Ok(Ok(seq_id)) => {
            cancel_guard
                .seq_id
                .store(seq_id, std::sync::atomic::Ordering::Release);
        }
        Ok(Err(_)) | Err(_) => return Err(engine_unavailable_error()),
    }

    let mut tokens = Vec::new();
    while let Some(sampled) = response_rx.recv().await {
        tokens.push(sampled);
    }
    cancel_guard.disarm();

    // The engine sends the reason right before dropping
    // `response_tx`. If we don't see one (engine panicked, or the
    // oneshot was dropped for some other reason), default to `"stop"`
    // for backwards compatibility.
    let finish_reason = match finish_reason_rx.await {
        Ok(vllm_traits::FinishReason::Length) => "length".to_string(),
        Ok(vllm_traits::FinishReason::Stop | vllm_traits::FinishReason::Cancelled) | Err(_) => {
            "stop".to_string()
        }
    };

    Ok(assemble_chat_response(
        state,
        &req,
        &request_id,
        &tokens,
        prompt_tokens_len,
        start,
        finish_reason,
    ))
}

/// Assemble the final `ChatResponse` after the engine has completed a
/// non-streaming chat request: decode tokens, emit the completion log,
/// construct the `ChatChoice`, compute usage, and wrap in `ChatResponse`.
///
/// Extracted from `handle_chat` to keep the caller's cognitive complexity
/// below the `pedantic` threshold.
fn assemble_chat_response(
    state: &ApiState,
    req: &ChatRequest,
    request_id: &str,
    tokens: &[vllm_traits::SampledToken],
    prompt_tokens_len: usize,
    start: std::time::Instant,
    finish_reason: String,
) -> ChatResponse {
    let raw_decode = state.tokenizer.decode(&token_ids(tokens));

    let completion_text = clean_completion_text(&state.tokenizer, &raw_decode);

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let output_tokens_len = tokens.len();

    tracing::info!(
        request_id = %request_id,
        model = %req.model,
        user = ?req.user,
        response_format = ?req.response_format,
        seed = ?req.seed,
        frequency_penalty = ?req.frequency_penalty,
        presence_penalty = ?req.presence_penalty,
        logit_bias_len = ?req.logit_bias.as_ref().map(std::collections::HashMap::len),
        logprobs = ?req.logprobs,
        top_logprobs = ?req.top_logprobs,
        output_tokens = output_tokens_len,
        duration_ms = duration_ms,
        "Request completed"
    );

    let choice = ChatChoice {
        index: 0,
        message: ChatMessage {
            role: "assistant".to_string(),
            content: completion_text,
            name: None,
        },
        // API-01 finish_reason propagation: see comment above;
        // emitted from the engine-supplied FinishReason so the client
        // sees `"length"` when the sequence hit `max_tokens`.
        finish_reason: Some(finish_reason),
        // P36 v0.3 wire-type follow-up engine wire-through: render
        // per-token logprobs (and top-K alternatives when the
        // request asked) from the engine's SampledToken stream.
        logprobs: build_chat_choice_logprobs(
            &state.tokenizer,
            tokens,
            req.logprobs,
            req.top_logprobs,
        ),
    };

    let usage = Usage::new(prompt_tokens_len, output_tokens_len);

    ChatResponse::new(
        format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        req.model.clone(),
        vec![choice],
        usage,
    )
}

/// Spawn one of N parallel candidates for an `n > 1` chat request
/// (P39 v0.x wire-type follow-up — engine wire-through helper for
/// `n`). Each candidate is an independent `EngineMessage::AddRequest`
/// using the exact same prompt + sampling params the user submitted
/// (except for the seed, which is derived deterministically via
/// `per_candidate_seed(req.seed, candidate_index)` so each candidate
/// draws from a distinct RNG stream — P34 per-sequence independence
/// contract).
///
/// **Structural mirror of `super::completions::spawn_n_candidate`**:
/// the completions variant operates on `CompletionRequest`; this
/// variant operates on `ChatRequest`. Both share the same spawn +
/// collect shape — submit `AddRequest`, drive `response_rx` to
/// natural close, await `finish_reason_rx`. Chat-specific differences
/// are isolated to the populator (chat uses inline forwarding of
/// `temperature` / `top_p` / `frequency_penalty` / `presence_penalty`
/// / `logit_bias` / `seed` / `top_logprobs` / `stop_token_sequences`
/// into `SamplingParams`, plus the chat-only `per_candidate_seed`
/// derivation).
///
/// **Sampling params:** delegates to [`populate_chat_sampling_params`]
/// — the chat-endpoint counterpart to `populate_completion_sampling_params`
/// in `completions.rs`. All three call sites (`handle_chat`,
/// `spawn_chat_n_candidate`, `spawn_chat_n_streaming_candidate`)
/// share this populator so the `OpenAI` → `SamplingParams` field set
/// stays in sync.
///
/// **Partial-failure semantics:** mirrors `spawn_n_candidate` — if
/// any candidate fails (engine error / overload / panic), the first
/// error wins and the other candidates' results are discarded. We
/// do NOT issue `EngineMessage::CancelRequest` for the still-running
/// candidates; they run to natural completion and free their
/// scheduler slots on their own (per the P37 rationale; per-candidate
/// `seq_id` tracking + cancel adds significant complexity for a corner
/// case).
async fn spawn_chat_n_candidate(
    state: ApiState,
    req: ChatRequest,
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
    // `max_tokens` is the upper bound on *generated* tokens — pass it
    // directly to the engine (no `prompt_tokens.len()` offset needed).
    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38: tokenize stop sequences (same semantics as handle_chat).
    let stop_token_sequences = tokenize_chat_stop_sequences(req.stop.as_ref(), &state.tokenizer)?;

    // Forward all sampling params + per-candidate seed via the shared
    // populator (P39 per-candidate seed derivation — candidate_index
    // gives each candidate a distinct seed for independent outputs).
    populate_chat_sampling_params(&mut request, &req, stop_token_sequences, candidate_index);

    validate_sampling_params(&request.sampling_params)?;

    let (response_tx, mut response_rx) = mpsc::channel(64);
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();
    // Each candidate owns its own sequence, so each needs its own guard: an
    // abandoned `n > 1` request must release all N, not just the first.
    let (seq_id_tx, seq_id_rx) = tokio::sync::oneshot::channel();
    let cancel_guard = CancelOnDrop {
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
        .map_err(|e| map_engine_send_error(&e))?;

    // Bounded like the streaming path: a wedged engine must fail the request
    // (503 engine_unavailable) rather than park this handler forever.
    match tokio::time::timeout(SEQ_ID_TIMEOUT, seq_id_rx).await {
        Ok(Ok(seq_id)) => {
            cancel_guard
                .seq_id
                .store(seq_id, std::sync::atomic::Ordering::Release);
        }
        Ok(Err(_)) | Err(_) => return Err(engine_unavailable_error()),
    }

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

/// Run the `n > 1` path on `/v1/chat/completions` (P39 v0.x wire-type
/// follow-up — engine wire-through helper for `n`). Spawns N parallel
/// candidates via [`spawn_chat_n_candidate`] (passing `i in 0..n` as
/// the `candidate_index`), joins them, and assembles ALL N
/// completions into the response (NOT ranked — distinct from
/// `best_of`'s "return ONE" semantics; chat does not have a `best_of`
/// field per `OpenAI` spec).
///
/// **Structural mirror of `super::completions::run_n_parallel_completions`:**
/// the completions variant assembles `Vec<CompletionChoice>` (each
/// with `text`); this variant assembles `Vec<ChatChoice>` (each with
/// `message: { role, content }`). The shape divergence is intentional
/// and follows the `OpenAI` wire contract — chat responses nest the
/// assistant's reply under `message`, completions expose it as a
/// flat `text` field.
///
/// **Per-candidate seed derivation:** each candidate's seed is
/// derived via `per_candidate_seed(req.seed, candidate_index)` (P39
/// Task 3 helper, accessible via `super::completions::per_candidate_seed`)
/// so the N streams produce distinct outputs (P34 per-sequence
/// independence contract). Without per-candidate seed derivation,
/// all N candidates would share the same seed and produce identical
/// outputs for non-greedy sampling — defeats the purpose of
/// `n > 1`.
///
/// **`usage.completion_tokens` = sum across N candidates.** Matches
/// `OpenAI`'s billing semantics — the client pays for N independent
/// generated streams, so the usage token count is the sum.
///
/// **Streaming interaction:** `n > 1` + `stream = true` is handled
/// by the streaming wire-through (Task 7), which uses a separate
/// helper that interleaves N SSE channels. This helper is
/// non-streaming-only — the `chat_completions` handler dispatches
/// to the streaming helper first when `stream = true`.
async fn run_n_parallel_chat(
    state: ApiState,
    req: ChatRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    prompt_tokens_len: usize,
    max_tokens: usize,
    correlation_id: &str,
) -> Result<ChatResponse, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // `n` is `Option<i64>` and a negative value would wrap to a huge `usize`
    // here. Callers reach this only through `chat_completions`, which runs
    // `validate_chat_request_fields` (`n >= 1`, `n <= MAX_N`) before dispatching
    // — so the cast is safe, but the guarantee lives one frame up.
    let n = req.n.unwrap_or(1) as usize;

    // Spawn N candidates. Each task is independent and runs in
    // parallel; we send all N `EngineMessage::AddRequest` messages
    // to the engine mailbox in quick succession so the engine sees
    // them as one batch (when N is small enough to fit the bounded
    // mailbox capacity — REL-01 saturation surfaces as the first
    // candidate's 503 try_send error, which we propagate below).
    //
    // **Identical to `run_n_parallel_completions`'s spawn loop**
    // — only the post-join assembly differs (ChatChoice has
    // `message` instead of `text`). P39 passes `i in 0..n` as the
    // `candidate_index` so each candidate gets a distinct
    // per-candidate seed via `per_candidate_seed(seed, i)`.
    // `JoinSet` rather than a `Vec<JoinHandle>`: dropping it aborts the
    // candidates that have not finished. With detached handles, an abandoned
    // request (client gone, or one candidate erroring and this function
    // returning early) left the remaining candidates running each candidate's
    // full generation for nobody.
    let mut candidates_set: tokio::task::JoinSet<_> = tokio::task::JoinSet::new();
    for i in 0..n {
        let state = state.clone();
        let req = req.clone();
        let prompt_tokens = prompt_tokens.clone();
        let correlation_id = correlation_id.to_string();
        candidates_set.spawn(spawn_chat_n_candidate(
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
    // comment in `spawn_chat_n_candidate`'s doc above).
    //
    // We carry BOTH the per-candidate `Vec<SampledToken>` AND its
    // `FinishReason` through to the assembly step. Each candidate
    // gets its own `ChatChoice` in the final response.
    // Results arrive in COMPLETION order, but `choices[]` must be laid out in
    // candidate order: `index` labels the candidate, so appending on arrival
    // would pair one candidate's content with another's index (and the order
    // could differ between two identical requests). Collect into slots
    // indexed by the candidate that produced them.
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
    // Each `ChatChoice` carries:
    // - `index`: 0-based candidate position (matches OpenAI's
    //   convention for `n > 1` responses).
    // - `message`: `{ role: "assistant", content }` — the decoded
    //   continuation with special tokens stripped (matches the
    //   single-shot path's `clean_completion_text` call).
    // - `logprobs`: per-candidate `ChatChoiceLogprobs` when the
    //   request asked for `logprobs = Some(true)` (P36 helper,
    //   reused per-candidate).
    // - `finish_reason`: per-candidate OpenAI string ("length" /
    //   "stop"). Mirrors the single-shot mapping.
    let choices: Vec<ChatChoice> = candidates
        .iter()
        .zip(candidate_finish_reasons.iter())
        .enumerate()
        .map(|(index, (tokens, finish_reason))| {
            build_chat_choice(
                &state.tokenizer,
                tokens,
                // Every slot was filled by the join loop above, which only
                // exits once the set is drained or a candidate error aborted
                // the request.
                finish_reason.unwrap_or(vllm_traits::FinishReason::Stop),
                index as i32,
                req.logprobs,
                req.top_logprobs,
            )
        })
        .collect();

    // usage: completion_tokens = sum across N candidates (OpenAI
    // billing convention — the client pays for N independent
    // streams). total_tokens = prompt_tokens + sum-completion-tokens.
    //
    // `prompt_tokens` deliberately is NOT multiplied by N. OpenAI's
    // chat-completions reference says only that with `n > 1` "you are
    // billed for generated tokens across all choices", and defines
    // `prompt_tokens` as "number of tokens in the prompt" — an input-side
    // property of the request, not of a choice. The N prefills are one
    // logical input; the N decodes are N logical outputs. Multiplying it
    // here would overstate an operator's reported prompt cost.
    let total_completion_tokens: usize = candidates.iter().map(Vec::len).sum();
    let usage = Usage::new(prompt_tokens_len, total_completion_tokens);
    Ok(ChatResponse::new(
        format!("chatcmpl-{}", uuid::Uuid::new_v4()),
        req.model,
        choices,
        usage,
    ))
}

/// OpenAI-compatible `/v1/chat/completions` HTTP handler.
///
/// Dispatches to either the streaming (SSE) or non-streaming path based on
/// `req.stream`. Both paths:
///   1. Validate the request (`validate_chat_request`).
///   2. Render the chat messages into a model-ready prompt using the
///      architecture's [`ChatTemplate`].
///   3. Encode, submit to the engine via `engine_tx`, and await tokens.
///   4. Decode + post-process the tokens back into OpenAI-shaped JSON (or
///      SSE chunks in the streaming case).
///
/// # Errors
///
/// Returns a `(StatusCode, ErrorResponse)` pair when:
///   - request validation fails (`BAD_REQUEST`)
///   - the engine channel is closed (`SERVICE_UNAVAILABLE`, code `engine_unavailable`)
///   - token decoding or response serialization fails
///
/// # Panics
///
/// Panics only if SSE chunk serialization fails (it cannot, given the
/// payload types are plain `serde_json`-derived structs).
pub async fn chat_completions(
    State(state): State<ApiState>,
    Extension(correlation_id): Extension<CorrelationId>,
    OpenaiJson(req): OpenaiJson<ChatRequest>,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // API-01: reject OpenAI fields the engine does not yet honour
    // BEFORE doing any work. Architecture-performance §5.1
    // "ChatRequest declares top-p, n, stop etc but handler/engine
    // does not fully apply them." Honest 400 > silent degradation.
    validate_chat_request_fields(&req)?;

    // structural validation (model/messages
    // non-empty, per-message role + content) runs here — BEFORE the
    // stream / n>1 dispatch — so every path shares the same gate.
    // Pre-fix `validate_chat_request` ran only inside `handle_chat`
    // (the n=1 non-stream path); the streaming and n>1 dispatches
    // (`stream_chat_completion`, `run_n_parallel_chat`,
    // `stream_n_parallel_chat`) never validated, so `messages: []` with
    // `stream: true` produced a 200 SSE of nothing instead of the 400
    // sync completions returns for an empty prompt (completions.rs:1402).
    validate_chat_request(&req)?;

    // never serve a request for a model that isn't loaded —
    // a typo'd or wrong id (`"gpt-4o"` against a Qwen deploy) previously
    // ran the loaded model and echoed the wrong id back with 200 (silent
    // wrong-model). Matches OpenAI's `404 model_not_found`. Strict only
    // when the tokenizer can name the loaded model (lenient for the
    // fallback/stub tokenizer and the test seam).
    validate_model_conformance(Some(&req.model), state.tokenizer.model_name())?;

    // Production-readiness §6: the correlation_id middleware
    // (mounted as the OUTERMOST layer in main.rs) installs a
    // `CorrelationId` in request extensions for every request —
    // honouring the client's X-Request-ID if well-formed, minting
    // a fresh `<unix-nanos-hex>-<process-counter-hex>` id otherwise.
    // We forward it into EngineMessage::AddRequest so the engine's
    // tracing::info_span!("engine.add_request", request_id) attaches
    // it to every synchronous log line in add_request and its
    // callees (scheduler admission, KV allocation, prefix-cache
    // lookup), enabling cross-layer log correlation.
    if req.stream.unwrap_or(false) {
        stream_chat_completion(state, &correlation_id.0, req).await
    } else {
        non_stream_chat_completion(state, &correlation_id.0, req).await
    }
}

/// Per-candidate channel handles returned by
/// [`spawn_chat_n_streaming_candidate`]. Mirrors the
/// `super::completions::StreamingCandidateChannels` struct used
/// by the completions parallel-streaming helper — the chat
/// variant is identical in shape, just used by the chat SSE
/// assembly loop instead of the completions SSE assembly loop.
///
/// The struct owns the receiver halves so the caller can drive the
/// per-candidate stream independently. The `response_rx` yields
/// `SampledToken` values one at a time; `finish_reason_rx` yields
/// the final `FinishReason` just before `response_tx` is dropped by
/// the engine (P38 API-01 contract); `seq_id_rx` yields the
/// engine-assigned `SeqId` for cancellation on client disconnect
/// (P37 production-readiness §4 — same pattern as the single-shot
/// `stream_chat_completion`).
struct ChatStreamingCandidateChannels {
    index: usize,
    response_rx: mpsc::Receiver<vllm_traits::SampledToken>,
    finish_reason_rx: Option<tokio::sync::oneshot::Receiver<vllm_traits::FinishReason>>,
    seq_id_rx: Option<tokio::sync::oneshot::Receiver<vllm_traits::SeqId>>,
}

/// Internal event flowing from the per-candidate forwarding tasks
/// into the SSE assemble loop (P39 v0.x wire-type follow-up —
/// streaming engine wire-through for `n > 1` on chat).
///
/// Each candidate contributes one `Token` event per generated
/// token (in arrival order across candidates — mpsc preserves
/// arrival order at the receiver). When the candidate's
/// `response_rx` closes, the forwarding task emits one `Finished`
/// event carrying the `FinishReason` learned from the
/// `finish_reason_rx` oneshot (the engine sends the reason just
/// before dropping `response_tx`, per P38 API-01).
#[derive(Debug)]
enum ChatNParallelSseEvent {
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
/// [`stream_n_parallel_chat`]. Owns the shared
/// `mpsc::Receiver<ChatNParallelSseEvent>`, the tokenizer (for
/// decoding each token), the per-candidate `FinishReason`
/// accumulator, and the cancel guards (one per candidate — P37
/// production-readiness §4 — dropped automatically if the SSE
/// stream is abandoned, which fires `EngineMessage::CancelRequest`
/// for each in-flight candidate).
struct ChatNParallelStreamingState {
    rx: mpsc::Receiver<ChatNParallelSseEvent>,
    tokenizer: std::sync::Arc<vllm_model::tokenizer::Tokenizer>,
    /// Per-candidate incremental UTF-8-safe stream decoders (index-aligned
    /// with the candidates). A multi-byte char split across two byte-level
    /// BPE tokens must not be flushed as `U+FFFD` between SSE chunks.
    decoders: Vec<vllm_model::tokenizer::StreamingDecoder>,
    /// `finish_reasons[i]` = `Some(reason)` once candidate `i` has
    /// emitted its `Finished` event; `None` while still active.
    /// Used to assemble the final SSE event once ALL N candidates
    /// have finalized (when every entry is `Some`).
    finish_reasons: Vec<Option<vllm_traits::FinishReason>>,
    /// Tracks which candidates have emitted at least one token
    /// event — used to emit the OpenAI-spec `role: "assistant"`
    /// marker on the FIRST event of each candidate's stream.
    /// `first_emitted[i]` is `true` once candidate `i`'s first
    /// `Token` event has been forwarded into the SSE stream.
    first_emitted: Vec<bool>,
    cancel_guards: Vec<std::sync::Arc<CancelOnDrop>>,
    /// aggregation of generated tokens across ALL N
    /// candidates, feeding the `include_usage` chunk's `completion_tokens`
    /// (`OpenAI` counts every choice's output).
    completion_tokens: usize,
    terminal: ChatNParallelTerminal,
}

#[derive(Debug)]
enum ChatNParallelTerminal {
    Streaming,
    /// emit the `choices: []` + `usage` chunk after
    /// the consolidated final chunk and before `[DONE]` (only reached when
    /// the request set `stream_options.include_usage`).
    EmitUsage,
    EmitDoneSentinel,
    Done,
}

/// Spawn one of N parallel streaming candidates for an `n > 1`
/// chat request (P39 v0.x wire-type follow-up — engine
/// wire-through helper for `n > 1` chat STREAMING). Mirrors
/// [`spawn_chat_n_candidate`]'s setup (build `Request`, tokenize
/// stop sequences, populate sampling params via
/// `super::completions::per_candidate_seed` with the
/// `candidate_index`, validate sampling params, then `try_send`
/// the `EngineMessage::AddRequest`) but DOES NOT collect the
/// per-token stream — returns the receiver channels so the SSE
/// loop can drive the per-candidate streams concurrently.
///
/// **Why a separate helper:** [`spawn_chat_n_candidate`] is
/// non-streaming only — it loops over `response_rx.recv().await`
/// to completion before returning. For streaming we need to keep
/// `response_rx` alive across many SSE events (one per token)
/// without joining the candidate prematurely. The split mirrors
/// how the single-shot `stream_chat_completion` inlines its own
/// setup inside the SSE closure: we extract the setup into a
/// helper so it can be called N times in a loop for the parallel
/// case.
///
/// **No `tokio::spawn` here:** the function returns immediately
/// after `try_send` — it does NOT await `response_rx`, so calling
/// it N times in a tight loop is fine (no head-of-line blocking).
/// The caller spawns one forwarding task per candidate that
/// drives the per-candidate stream into a shared SSE event
/// channel.
///
/// **`seq_id_tx` is set:** unlike the non-streaming
/// [`spawn_chat_n_candidate`] (which passes `None`), this helper
/// sets `seq_id_tx = Some(_)` so the caller can recover the
/// engine-assigned `SeqId` for cancellation on client disconnect
/// (P37 production-readiness §4). The caller awaits `seq_id_rx`
/// with a 1 s timeout after spawning all N (matches the
/// single-shot `stream_chat_completion` pattern).
///
/// Declared `async` for caller compatibility (all callers use `.await`).
/// The body is synchronous today but may require async engine submission
/// or tokenizer operations in the future.
#[allow(clippy::unused_async)]
async fn spawn_chat_n_streaming_candidate(
    state: ApiState,
    req: ChatRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    max_tokens: usize,
    correlation_id: String,
    candidate_index: usize,
) -> Result<ChatStreamingCandidateChannels, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // `max_tokens` is the upper bound on *generated* tokens — pass it
    // directly to the engine (no `prompt_tokens.len()` offset needed).
    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38: tokenize stop sequences (same semantics as handle_chat /
    // spawn_chat_n_candidate).
    let stop_token_sequences = tokenize_chat_stop_sequences(req.stop.as_ref(), &state.tokenizer)?;

    // Forward all sampling params + per-candidate seed via the shared
    // populator (P39 per-candidate seed derivation).
    populate_chat_sampling_params(&mut request, &req, stop_token_sequences, candidate_index);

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
        .map_err(|e| map_engine_send_error(&e))?;

    Ok(ChatStreamingCandidateChannels {
        index: candidate_index,
        response_rx,
        finish_reason_rx: Some(finish_reason_rx),
        seq_id_rx: Some(seq_id_rx),
    })
}

/// Build one `CancelOnDrop` guard per candidate `seq_id` (P39
/// v0.x wire-type follow-up — chat `n > 1` streaming helper).
///
/// Mirrors `super::completions::build_n_cancel_guards`; the
/// chat variant exists separately because the chat `request_id`
/// prefix differs (`chatcmpl-` for chat, `cmpl_` for completions
/// per the `OpenAI` convention — chat responses use `chatcmpl-…`,
/// completions responses use `cmpl-…`).
///
/// Used in two places in [`stream_n_parallel_chat`]:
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
fn build_chat_n_cancel_guards(
    state: &ApiState,
    seq_ids: &[vllm_traits::SeqId],
) -> Vec<std::sync::Arc<CancelOnDrop>> {
    seq_ids
        .iter()
        .map(|&seq_id| {
            std::sync::Arc::new(CancelOnDrop {
                engine_tx: state.engine_tx.clone(),
                seq_id: std::sync::atomic::AtomicU64::new(seq_id),
                fired: std::sync::atomic::AtomicBool::new(false),
                request_id: format!(
                    "chatcmpl_{}",
                    uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
                ),
            })
        })
        .collect()
}

/// Run the `n > 1` STREAMING path on `/v1/chat/completions`
/// (P39 v0.x wire-type follow-up — engine wire-through helper
/// for `n` × `stream = true`). Spawns N parallel candidates via
/// [`spawn_chat_n_streaming_candidate`], interleaves their
/// per-token streams into one SSE event stream, and emits
/// `[DONE]` after all N finalize.
///
/// **Deviation from spec §4.3:** the spec sketches a
/// `StreamingCandidateState` struct + `assemble_streaming_event
/// (candidates: &[StreamingCandidateState]) -> serde_json::Value`
/// helper that runs after every `select!` round across the N
/// `response_rx` channels (one `select!` macro with N branches,
/// one state vec, one helper call per round). This implementation
/// instead uses an **arrival-order merge via forwarding tasks**:
/// each candidate has a `tokio::spawn`'d forwarding task that
/// pushes `ChatNParallelSseEvent`s into a shared mpsc channel,
/// and the SSE assemble loop (`stream::unfold` over the channel)
/// emits one event per arrival. Why the deviation:
///
/// - **No head-of-line blocking.** A round-locked merge would
///   inflate per-event latency to the slowest candidate —
///   wasteful when one candidate finishes much later than the
///   others. Arrival-order merge keeps per-event latency tight
///   while still emitting every candidate's `index` + tokens
///   across the stream.
/// - **Simpler state machine.** The forwarding tasks own the
///   per-candidate state machine (token loop → finalize → emit
///   `Finished`); the assemble loop is a single `match` over the
///   shared channel. No need to hand-roll a `select!` macro with
///   N branches or maintain a `Vec<StreamingCandidateState>`
///   between rounds.
/// - **No separate `assemble_streaming_event` helper.** Event
///   assembly is inlined in the `stream::unfold` closure (the
///   two emit sites — per-token arrival + intermediate/terminal
///   finish — are 4-5 lines each). Pulling them into a helper
///   would add indirection without removing duplication.
///
/// The wire shape is preserved: token events carry ONE choice
/// with `index + delta.content` (per the spec's per-token emit),
/// intermediate per-candidate finish events carry the just-
/// finished candidate's `index + finish_reason` only, and the
/// final consolidated event carries N choices with
/// `finish_reason` each (per the spec's
/// `assemble_streaming_event` close-of-stream behavior). The
/// wire-shape tests pin this contract.
///
/// **Per-event shape:** `choices: [{index: usize, delta: {
/// role?: "assistant", content?: String }, finish_reason?:
/// String}, ...]` — one entry per candidate that produced a new
/// token OR just finalized in this round. The FIRST event of
/// each candidate's stream carries `delta: { role: "assistant"
/// }` (no `content`) per the `OpenAI` chat streaming convention;
/// subsequent events carry `delta: { content: text }` only.
/// Events are emitted on a per-token-arrival basis
/// (arrival-order merge — whichever candidate's token arrives
/// first gets emitted first). This is intentionally simple: it
/// satisfies the wire-shape tests (indices 0..N appear across
/// events; final event carries `finish_reason` for each index)
/// without imposing a round-locking barrier that would inflate
/// per-event latency when one candidate is slower than the
/// others.
///
/// **Final event:** when ALL N candidates have emitted their
/// `Finished` event, the SSE loop emits ONE event with the full
/// `choices` array (length N) where each entry carries the
/// candidate's `finish_reason` (mapped from
/// [`vllm_traits::FinishReason`] → `OpenAI` string per the same
/// mapping used by `run_n_parallel_chat` /
/// `stream_chat_completion`). Immediately after that event,
/// `[DONE]` is emitted and the stream closes.
///
/// **Cancellation:** each candidate gets its own `CancelOnDrop`
/// guard keyed on the engine-assigned `SeqId` (P37
/// production-readiness §4). If the SSE stream is abandoned
/// (client disconnect), all guards Drop simultaneously and fire
/// `EngineMessage::CancelRequest` for each in-flight candidate —
/// so we don't leak scheduler slots on half-read streams. On
/// natural completion, all guards are disarmed via
/// [`CancelOnDrop::disarm`] so the Drop impl is a no-op.
///
/// **Seq-id round-trip:** after spawning all N candidates we
/// await each `seq_id_rx` with a 1 s timeout (matches the
/// single-shot `stream_chat_completion` pattern in
/// `chat_completions()`). On timeout / error we return 503
/// `engine_unavailable` — the engine failed to admit the
/// candidate in time, so we can't safely proceed.
#[allow(clippy::too_many_arguments)]
async fn stream_n_parallel_chat(
    state: ApiState,
    correlation_id: &str,
    req: ChatRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    max_tokens: usize,
    model: String,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    let n = req.n.unwrap_or(1) as usize;
    let request_id = format!(
        "req_{}",
        uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
    );

    // Spawn N streaming candidates. Each call returns immediately
    // (no awaiting of `response_rx`) so the loop fires all N
    // `EngineMessage::AddRequest` messages in quick succession —
    // the engine sees them as a batch (when N is small enough to
    // fit the bounded mailbox capacity; REL-01 saturation
    // surfaces as the first candidate's 503 try_send error).
    let mut candidate_channels: Vec<ChatStreamingCandidateChannels> = Vec::with_capacity(n);
    for i in 0..n {
        let state = state.clone();
        let req = req.clone();
        let prompt_tokens = prompt_tokens.clone();
        let correlation_id_inner = correlation_id.to_string();
        let ch = spawn_chat_n_streaming_candidate(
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
    // 1 s timeout (Task 7 deviation from Task 5 — mirrors Task 5's
    // pattern). The pre-refactor loop awaited each `seq_id_rx`
    // sequentially with a fresh 1 s timeout per iteration, so the
    // worst-case blocking time on a partial engine stall was N ×
    // 1 s before the handler 503'd (for n = 8 that's up to ~8 s
    // of HTTP handler blocked).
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
    // drop them at the error-return site, so the Drop impl
    // fires `EngineMessage::CancelRequest` for every admitted
    // sequence. Without this cleanup, partial admission would
    // leak the admitted sequences to the scheduler until
    // max_tokens. The un-admitted candidates have `seq_id = 0`
    // (rejected-admission sentinel); the guard's Drop impl
    // returns early on `seq_id = 0` so they don't fire a wasted
    // CancelRequest.
    //
    // **Shared-timeout fallback:** if the SHARED timeout fires
    // before any candidate's seq_id arrives, we can't identify
    // which admitted (the engine assigns seq_id synchronously
    // inside `add_request` but we never read the result). This
    // is the same best-effort cleanup path as the non-streaming
    // `run_n_parallel_chat` partial-failure comment: admitted
    // candidates run to natural max_tokens and free their
    // scheduler slots on their own.
    let seq_id_futures: Vec<_> = candidate_channels
        .iter_mut()
        .enumerate()
        .map(|(idx, ch)| {
            let rx = ch
                .seq_id_rx
                .take()
                // invariant: `CandidateChannel` is always constructed with
                // `Some(seq_id_rx)` by `spawn_chat_n_streaming_candidate`.
                .expect("seq_id_rx is set by spawn_chat_n_streaming_candidate");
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
                drop(build_chat_n_cancel_guards(&state, &admitted_ids));
                return Err(engine_unavailable_error());
            }
            ids
        }
        Err(_elapsed) => {
            // Shared timeout — see the fallback note above.
            return Err(engine_unavailable_error());
        }
    };

    // Build one CancelOnDrop guard per candidate. Drop on stream
    // abandonment → CancelRequest for each in-flight sequence
    // (so we don't leak scheduler slots). Disarmed on natural
    // completion so Drop is a no-op.
    let cancel_guards: Vec<std::sync::Arc<CancelOnDrop>> =
        build_chat_n_cancel_guards(&state, &seq_ids);

    // Shared SSE event channel: one forwarding task per candidate
    // pushes its tokens + final finish_reason into this channel;
    // the SSE assemble loop below drains it. mpsc preserves
    // arrival order at the receiver, so the assembled SSE stream
    // reflects actual engine emission order across candidates.
    let (sse_tx, sse_rx) = mpsc::channel::<ChatNParallelSseEvent>(64);

    // Spawn one forwarding task per candidate. Each task drains
    // its candidate's `response_rx`, emitting one
    // `ChatNParallelSseEvent::Token` per sampled token, then one
    // `ChatNParallelSseEvent::Finished` with the candidate's
    // `FinishReason` once the channel closes (and the
    // `finish_reason_rx` oneshot resolves). Drop of `sse_tx`
    // happens after the loop (below) so the receiver can detect
    // completion when all N forwarding tasks finish.
    for mut ch in candidate_channels {
        let sse_tx = sse_tx.clone();
        let candidate_index = ch.index;
        tokio::spawn(async move {
            while let Some(token) = ch.response_rx.recv().await {
                if sse_tx
                    .send(ChatNParallelSseEvent::Token {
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
            // when the oneshot was dropped without a value
            // (engine panic between the two steps).
            let fr = match ch.finish_reason_rx.take() {
                Some(frx) => frx.await.unwrap_or(vllm_traits::FinishReason::Stop),
                None => vllm_traits::FinishReason::Stop,
            };
            let _ = sse_tx
                .send(ChatNParallelSseEvent::Finished {
                    index: candidate_index,
                    finish_reason: fr,
                })
                .await;
        });
    }
    // Drop the original sender so the SSE assemble loop's
    // receiver returns `None` once all N forwarding tasks
    // complete (natural closure path — defensive; we don't rely
    // on it because the terminal-state machine handles `Done`
    // explicitly).
    drop(sse_tx);

    // SSE assemble loop. Reads `ChatNParallelSseEvent`s from the
    // shared channel and emits one `Event` per token arrival +
    // one final event when all N candidates have finalized,
    // then `[DONE]`.
    //
    // **Why arrival-order rather than round-locked:** a true
    // round-locked merge (`join_all` over the N active
    // `response_rx`s per round) would inflate per-event latency
    // to the slowest candidate — wasteful when one candidate
    // finishes much later than the others. Arrival-order merge
    // (one event per token arrival, interleaved via mpsc
    // ordering) keeps per-event latency tight while still
    // satisfying the wire-shape contract (every candidate
    // contributes its `index` + tokens across the stream; final
    // event carries `finish_reason` per index).
    let tokenizer = state.tokenizer.clone();
    // honor `stream_options.include_usage` on the
    // n > 1 path too — the usage chunk is emitted after the consolidated
    // final chunk and before `[DONE]`, with `completion_tokens` counting
    // ALL N candidates' generated tokens. `req` / `prompt_tokens` are
    // still owned here (cloned into each candidate spawn above).
    let include_usage = req.stream_options.is_some_and(|s| s.include_usage);
    let prompt_tokens_len = prompt_tokens.len();
    // capture one stream-epoch `created` (seconds) so every
    // chunk on this n > 1 stream reports the same timestamp (the raw
    // `json!` consolidated chunk previously omitted `created` entirely).
    let created = crate::util::time::unix_now_secs();
    // one completion id per streamed response (the n > 1
    // candidates MERGE into a single response, so one id identifies the
    // whole stream); the old hardcoded `"chatcmpl-stream"` constant hit
    // every stream. Cloned inside the closure so all chunks agree.
    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let stream = stream::unfold(
        ChatNParallelStreamingState {
            rx: sse_rx,
            tokenizer,
            decoders: (0..n)
                .map(|_| vllm_model::tokenizer::StreamingDecoder::new())
                .collect(),
            finish_reasons: vec![None; n],
            first_emitted: vec![false; n],
            cancel_guards,
            completion_tokens: 0,
            terminal: ChatNParallelTerminal::Streaming,
        },
        move |mut state| {
            let model = model.clone();
            let request_id = request_id.clone();
            let completion_id = completion_id.clone();
            async move {
                match state.terminal {
                    ChatNParallelTerminal::Done => None,
                    ChatNParallelTerminal::EmitUsage => {
                        // OpenAI streaming-usage
                        // contract on the n > 1 path — one final chunk with
                        // `choices: []` and the real usage (completion_tokens
                        // aggregated across all N candidates), after the
                        // consolidated final chunk and before `[DONE]`.
                        let usage_chunk = ChatChunk::new_usage_chunk(
                            completion_id.clone(),
                            model.clone(),
                            created,
                            Usage::new(prompt_tokens_len, state.completion_tokens),
                        );
                        let usage_payload = serde_json::to_string(&usage_chunk)
                            // invariant: ChatChunk is a plain serde-derived struct with no failing
                            // serialize path.
                            .expect("Failed to serialize chat chunk");
                        state.terminal = ChatNParallelTerminal::EmitDoneSentinel;
                        Some((
                            Ok::<Event, Infallible>(Event::default().data(usage_payload)),
                            state,
                        ))
                    }
                    ChatNParallelTerminal::EmitDoneSentinel => {
                        state.terminal = ChatNParallelTerminal::Done;
                        Some((
                            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                            state,
                        ))
                    }
                    ChatNParallelTerminal::Streaming => match state.rx.recv().await {
                        Some(ChatNParallelSseEvent::Token { index, token }) => {
                            // this generated token
                            // counts toward the include_usage chunk across
                            // ALL candidates.
                            state.completion_tokens += 1;
                            // Per-token arrival: emit one event with a
                            // single choice carrying this candidate's
                            // decoded content + index + delta. The
                            // FIRST event of each candidate's stream
                            // carries `role: "assistant"` per the
                            // OpenAI chat streaming convention;
                            // subsequent events carry `content` only.
                            // decode through the per-candidate
                            // streaming decoder so a multi-byte char split
                            // across two tokens is not flushed as U+FFFD.
                            let text = state.decoders[index].push(&state.tokenizer, token.token);
                            let delta = if state.first_emitted[index] {
                                // Subsequent event: content only.
                                ChatMessage {
                                    role: String::new(),
                                    content: if should_skip_token_text(&state.tokenizer, &text) {
                                        String::new()
                                    } else {
                                        text
                                    },
                                    name: None,
                                }
                            } else {
                                // First event for this candidate:
                                // role marker + content. The role
                                // field is the OpenAI-spec
                                // `assistant` marker so clients can
                                // initialize the choice's author on
                                // the first delta.
                                state.first_emitted[index] = true;
                                ChatMessage {
                                    role: "assistant".to_string(),
                                    content: if should_skip_token_text(&state.tokenizer, &text) {
                                        String::new()
                                    } else {
                                        text
                                    },
                                    name: None,
                                }
                            };
                            let chunk = ChatChunk::new(
                                completion_id.clone(),
                                model.clone(),
                                created,
                                ChatChunkChoice {
                                    index: index as i32,
                                    delta,
                                    finish_reason: None,
                                    logprobs: None,
                                },
                            );
                            let sse_payload = serde_json::to_string(&chunk)
                                // invariant: ChatChunk is a plain serde-derived struct with no
                                // failing serialize path.
                                .expect("Failed to serialize chat chunk");
                            Some((Ok(Event::default().data(sse_payload)), state))
                        }
                        Some(ChatNParallelSseEvent::Finished {
                            index,
                            finish_reason,
                        }) => {
                            // Candidate `index` just finalized. Record
                            // its finish_reason and decide whether to
                            // emit an intermediate (this-candidate-
                            // only) finish event or the consolidated
                            // final event (all N finish_reasons).
                            state.finish_reasons[index] = Some(finish_reason);
                            // flush this candidate's held-back
                            // bytes (a partial char at stream end) so they
                            // are emitted with its finish event, not dropped.
                            let tail = state.decoders[index].flush(&state.tokenizer);
                            let all_done = state.finish_reasons.iter().all(Option::is_some);
                            let reason_string = match finish_reason {
                                vllm_traits::FinishReason::Length => "length",
                                vllm_traits::FinishReason::Stop
                                | vllm_traits::FinishReason::Cancelled => "stop",
                            };
                            if all_done {
                                // Final event: emit ONE chunk with
                                // all N choices, each carrying its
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
                                tracing::info!(
                                    request_id = %request_id,
                                    "Streaming n > 1 request completed"
                                );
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
                                        serde_json::json!({
                                            "index": i,
                                            // preserve the
                                            // candidate's held-back tail in
                                            // its final delta. The candidate
                                            // that just finalized (the one
                                            // that made all_done true) was
                                            // ALREADY flushed into `tail`
                                            // above — `flush()` clears
                                            // pending, so re-flushing it
                                            // here would return "" and drop
                                            // its split multi-byte chars
                                            // Other
                                            // candidates flushed at their
                                            // own intermediate finish
                                            // events; their re-flush here is
                                            // harmlessly empty.
                                            "delta": {
                                                "content": if i == index {
                                                    tail.clone()
                                                } else {
                                                    state.decoders[i].flush(&state.tokenizer)
                                                },
                                                // the
                                                // consolidated chunk is the
                                                // ONLY delta a zero-token
                                                // candidate ever gets (roles
                                                // of token-emitting candidates
                                                // were set on their earlier
                                                // token chunks) — carry the
                                                // `assistant` marker for those.
                                                "role": if state.first_emitted[i] {
                                                    ""
                                                } else {
                                                    "assistant"
                                                },
                                            },
                                            "finish_reason": reason_str,
                                        })
                                    })
                                    .collect();
                                let chunk = serde_json::json!({
                                    "id": completion_id.clone(),
                                    "object": "chat.completion.chunk",
                                    // `created` was missing on the
                                    // raw-json n > 1 consolidated chunk (schema
                                    // requires it); carry the stream-epoch value.
                                    "created": created,
                                    "model": model,
                                    "choices": choices,
                                });
                                // route the usage
                                // chunk before [DONE] when requested.
                                state.terminal = if include_usage {
                                    ChatNParallelTerminal::EmitUsage
                                } else {
                                    ChatNParallelTerminal::EmitDoneSentinel
                                };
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
                                let chunk = ChatChunk::new(
                                    completion_id.clone(),
                                    model.clone(),
                                    created,
                                    ChatChunkChoice {
                                        index: index as i32,
                                        delta: ChatMessage {
                                            // a
                                            // candidate that finalized with
                                            // ZERO token chunks has this
                                            // finish delta as its first (and
                                            // only) delta — it must carry the
                                            // `assistant` role marker like any
                                            // first delta. Candidates that
                                            // already emitted tokens carry "".
                                            role: if state.first_emitted[index] {
                                                String::new()
                                            } else {
                                                "assistant".to_string()
                                            },
                                            // preserve the
                                            // candidate's held-back tail.
                                            content: tail,
                                            name: None,
                                        },
                                        finish_reason: Some(reason_string.to_string()),
                                        logprobs: None,
                                    },
                                );
                                let sse_payload = serde_json::to_string(&chunk)
                                    // invariant: ChatChunk is a plain serde-derived struct with no
                                    // failing serialize path.
                                    .expect("Failed to serialize chat chunk");
                                // this finish delta was this
                                // candidate's first (zero-token) delta, so its
                                // role marker is now spent — the consolidated
                                // chunk must not repeat it.
                                state.first_emitted[index] = true;
                                Some((Ok(Event::default().data(sse_payload)), state))
                            }
                        }
                        None => {
                            // All forwarding tasks dropped their
                            // senders without sending a Finished
                            // event for every candidate — this is a
                            // defensive path (shouldn't happen in
                            // practice because the Finished event
                            // always follows the last Token event
                            // before response_rx closes). Disarm
                            // guards and terminate cleanly.
                            for guard in &state.cancel_guards {
                                guard.disarm();
                            }
                            None
                        }
                    },
                }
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

/// Streaming (SSE) variant of `/v1/chat/completions`.
///
/// Builds the prompt, submits the request to the engine, and pipes each
/// emitted token through the chat-template tokenizer into an SSE stream
/// of [`ChatChunk`]s. A trailing `[DONE]` sentinel is appended when the
/// engine channel closes.
///
/// # Errors
///
/// Returns `SERVICE_UNAVAILABLE` (code `engine_unavailable`) when the
/// engine channel is closed at submission time. Streaming itself cannot
/// fail mid-flight — the SSE transport is best-effort and a client
/// disconnect simply drops the remaining chunks.
///
/// # Panics
///
/// Panics only if SSE chunk serialization fails (it cannot, given the
/// payload types are plain `serde_json`-derived structs).
// `async` is intentional for symmetry with `non_stream_chat_completion`
// and to leave room for future async work (e.g., metrics collection,
// tracing spans) without another signature change. Currently the
// streaming prep is fully synchronous (`UnboundedSender::send` is
// sync), so clippy flags this — silence here, not in the caller.
#[allow(clippy::unused_async)]
async fn stream_chat_completion(
    state: ApiState,
    correlation_id: &str,
    req: ChatRequest,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // Terminal state machine for SSE streaming:
    // Streaming → (EmitUsage) → EmitDoneSentinel → Done.
    // `EmitUsage` is only taken when the request set
    // `stream_options.include_usage` (OpenAI streaming-usage contract).
    // Must be declared before any statements — Rust hoists items to scope start.
    enum Terminal {
        Streaming,
        EmitUsage,
        EmitDoneSentinel,
        Done,
    }

    let start = std::time::Instant::now();
    // capture one stream-epoch `created` so EVERY chunk on
    // this stream reports the same timestamp — `ChatChunk::new` /
    // `new_usage_chunk` now require the value (they no longer stamp a
    // per-chunk `unix_now_secs()`). Matches the n > 1 path.
    let created = crate::util::time::unix_now_secs();
    // OpenAI's SSE chunk `id` identifies ONE completion, so
    // every chunk on this stream must carry the same per-request unique
    // value, not the old hardcoded `"chatcmpl-stream"` constant (which
    // every concurrent stream shared — a client deduping/correlating by
    // `id` collided). Mirrors the non-streaming `chatcmpl-<uuid>`
    // convention. Captured immutably like `model` — the unfold closure
    // clones it, so all chunks agree without threading it through the
    // state tuple.
    let completion_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let request_id = format!(
        "req_{}",
        uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
    );
    let template = ChatTemplate::for_architecture(state.architecture);
    let prompt = build_prompt_from_messages(template, &req.messages);
    let prompt_tokens = state.tokenizer.encode(&prompt);
    let prompt_tokens_len = prompt_tokens.len();

    tracing::info!(
        request_id = %request_id,
        user = ?req.user,
        response_format = ?req.response_format,
        seed = ?req.seed,
        frequency_penalty = ?req.frequency_penalty,
        presence_penalty = ?req.presence_penalty,
        logit_bias_len = ?req.logit_bias.as_ref().map(std::collections::HashMap::len),
        logprobs = ?req.logprobs,
        top_logprobs = ?req.top_logprobs,
        model = %req.model,
        prompt_tokens = prompt_tokens_len,
        "Streaming request started"
    );

    let max_tokens = usize::try_from(req.max_tokens.unwrap_or(100)).unwrap_or(100);
    // the OpenAI streaming-usage contract. When the
    // request sets `stream_options.include_usage`, the stream emits one extra
    // final chunk (after the `finish_reason` chunk) whose `choices` is `[]` and
    // whose `usage` carries the real prompt/completion token counts — before
    // `[DONE]`. Captured as a plain `bool` so the unfold closure can read it
    // after `req` is moved into `AddRequest`.
    let include_usage = req.stream_options.is_some_and(|s| s.include_usage);

    // Production-readiness §4: context-length gate (streaming variant).
    check_context_length(prompt_tokens_len, max_tokens, state.max_model_len)?;

    let model = req.model.clone();

    // P39 n > 1 streaming dispatch (Task 7): when the user asks
    // for `n > 1` AND `stream = true` (we already dispatched
    // `stream = false` in `non_stream_chat_completion` which
    // forwards to `run_n_parallel_chat`), spawn N parallel
    // candidates via [`stream_n_parallel_chat`] and assemble an
    // interleaved SSE event stream with one `choices` entry per
    // candidate per event (per-event shape: `choices: [{index,
    // delta, finish_reason?}, ...]`). The validator has already
    // rejected `n > MAX_N` (8) and `n < 1` (Task 1, spec §4.6.1)
    // so we only fire this branch for valid `n > 1`.
    //
    // **Inserted BEFORE the single-shot streaming path** so
    // `n > 1` always wins over the single-shot handler. The
    // single-shot path is unchanged for `n = 1` / `None` (zero-
    // overhead contract — Task 6 unit test `test_chat_n_one_is_
    // noop_baseline` pins this).
    //
    // **Why pre-build `prompt_tokens` here:** every candidate
    // shares the same prompt + sampling params (except for the
    // seed, which is derived per-candidate inside the
    // populator). Building the prompt + tokenizing once and
    // forwarding `prompt_tokens` to N candidates is cheaper than
    // asking each candidate to rebuild the prompt string +
    // tokenize. The completions streaming helper does the same
    // in the `completions()` handler (Task 5).
    if req.n.unwrap_or(1) > 1 {
        return stream_n_parallel_chat(
            state,
            correlation_id,
            req,
            prompt_tokens,
            max_tokens,
            model,
        )
        .await;
    }

    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);
    if let Some(temp) = req.temperature {
        request.sampling_params.temperature = temp;
    }

    // Forward `top_p` to the engine (streaming variant). The non-
    // streaming handler above does the same wire-through; this
    // closes the parity gap for SSE clients so nucleus sampling is
    // honored on streaming completions too. See `non_stream_chat_
    // completion` for the full rationale on the engine's
    // `sample_batch_with_params` honour path.
    if let Some(top_p) = req.top_p {
        request.sampling_params.top_p = top_p;
    }

    // Forward `frequency_penalty` to the engine's
    // `repeat_penalty` slot (streaming variant; P27 declaration +
    // P29 sign-aware engine refactor). See the matching block in
    // `non_stream_chat_completion` for the full rationale on the
    // mapping `(1.0 + fp).max(1e-3)` and why the 1e-3 floor is
    // needed to prevent divide-by-zero at extreme negative values.
    // The streaming variant mirrors the non-streaming wire-through
    // so SSE clients see the same penalty behavior as unary
    // clients (including the boost semantic for negative values
    // now that the engine is sign-aware).
    if let Some(fp) = req.frequency_penalty {
        request.sampling_params.repeat_penalty = (1.0 + fp).max(1e-3);
    }

    // Forward `presence_penalty` to the engine's
    // `SamplingParams::presence_penalty` slot (P28 v0.3
    // wire-type follow-up — engine wire-through). Mirrors the
    // non-streaming handler above; see that block for the full
    // rationale on `apply_presence_penalty` and the difference
    // from `apply_repeat_penalty` (presence-style vs
    // frequency-style).
    if let Some(pp) = req.presence_penalty {
        request.sampling_params.presence_penalty = pp;
    }

    // Forward `logit_bias` to the engine's new
    // `SamplingParams::logit_bias` slot (P30 v0.3 wire-type
    // follow-up — engine wire-through). The engine's
    // `apply_logit_bias` adds each map value to the logit at the
    // corresponding token position before the temperature / top-k /
    // top-p pipeline, matching OpenAI's "logit_bias" semantic
    // (positive = increase probability, negative = decrease
    // probability). Per OpenAI spec the values are constrained to
    // the `[-100, 100]` range; the validator
    // (`validate_chat_request_fields`) rejects NaN / ±infinity /
    // out-of-range values with `400`, so we only need to forward
    // the field here. Token IDs are *not* validated — any
    // `TokenId` (which is a `u32`) is accepted, and out-of-vocab
    // IDs are silently ignored at sampling time (matches OpenAI's
    // server behaviour). The `apply_logit_bias` helper skips when
    // the map is empty or `None`, so omitting the field is a no-op.
    if let Some(ref lb) = req.logit_bias {
        request.sampling_params.logit_bias = Some(lb.clone());
    }

    // Forward `seed` to the engine's new `SamplingParams::seed` slot
    // (P34 v0.2 wire-type follow-up — engine wire-through). OpenAI's
    // `seed` is `i64`; we cast to `u64` via `as` (wrapping negatives
    // per Rust's `i64 as u64` semantics). This is safe per OpenAI
    // spec because the seed is "best effort" and the engine only
    // uses it to seed the RNG — wrapping produces a deterministic
    // but distinct RNG state for each distinct i64 input, which is
    // exactly the contract the user asked for. The validator on the
    // HTTP layer accepts any `i64` (no range / sign check per OpenAI
    // spec) so we only need to copy the field here. The engine's
    // `sample_one_with_params` reads `params.seed` once per call
    // and builds a fresh `StdRng::seed_from_u64` when `Some(_)`
    // — giving the OpenAI-spec "same seed + same model + same prompt
    // → same output" contract end-to-end. Greedy paths
    // (`temperature = 0` / `top_p = 1.0`) bypass the RNG entirely
    // so the seed has no observable effect in those modes (also
    // matches OpenAI's spec — seed is only "best effort"
    // determinism for sampling, not for greedy).
    if let Some(seed) = req.seed {
        request.sampling_params.seed = Some(seed as u64);
    }

    // Forward `top_logprobs` to the engine's new
    // `SamplingParams::top_logprobs` slot (P36 v0.3 wire-type
    // follow-up — engine wire-through). The chat endpoint's valid
    // range is `0..=20`; validation lives on the HTTP layer
    // (`validate_chat_logprobs`). The engine's `sample_one_with_params`
    // checks `params.top_logprobs.is_some()` and runs a partial
    // top-K selection on the post-filter logits only when the request
    // asked for top-K — the default-path overhead stays at zero.
    request.sampling_params.top_logprobs = req.top_logprobs;

    // P38 v0.3 wire-type engine wire-through: tokenize the user's
    // stop strings at the HTTP boundary and forward as
    // `SamplingParams::stop_token_sequences`. None and Some(empty)
    // are both treated as "no stop check" (the engine skips the
    // matches_stop_sequences call entirely in that case).
    //
    // Tokenization errors: if all stop strings tokenize to zero
    // tokens (e.g. user passed only whitespace-only strings that
    // slipped past the validator in unusual tokenizer edge cases),
    // reject with 400 so the caller gets a clear error instead of
    // a silent no-op.
    if let Some(stop) = req.stop.as_ref()
        && !stop.is_empty()
    {
        let tokenized: Vec<Vec<vllm_traits::TokenId>> = stop
            .iter()
            .map(|s| state.tokenizer.encode(s))
            .filter(|toks| !toks.is_empty())
            .collect();
        if tokenized.is_empty() {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(
                    "stop sequences tokenize to zero tokens (no tokenizable content)",
                    "invalid_request_error",
                )),
            ));
        }
        request.sampling_params.stop_token_sequences = Some(tokenized);
    }

    // Reject sampling parameters the engine cannot honour (currently
    // beam_width > 1) BEFORE enqueuing — see `sampling_validation`.
    validate_sampling_params(&request.sampling_params)?;

    // Production-readiness recommendation: allocate a seq_id
    // round-trip oneshot so we can learn the engine-assigned id
    // and forward `EngineMessage::CancelRequest` if the client
    // disconnects mid-stream. Without this, the engine keeps
    // generating tokens for a caller that has already gone away,
    // wasting GPU cycles and KV-block slots.
    let (seq_id_tx, seq_id_rx) = tokio::sync::oneshot::channel();
    let (response_tx, response_rx) = mpsc::channel(64);
    // API-01 finish_reason propagation: parallel to `seq_id_tx`, the
    // engine sends the [`FinishReason`] (length, cancelled, …) through
    // this oneshot before dropping the token response channel. The
    // streaming unfold races this against `response_rx` so the final
    // chunk carries the OpenAI-correct `finish_reason` instead of the
    // pre-fix hardcoded `"stop"`.
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();
    state
        .engine_tx
        .try_send(vllm_core::types::EngineMessage::AddRequest {
            request: Box::new(request),
            response_tx,
            seq_id_tx: Some(seq_id_tx),
            finish_reason_tx: Some(finish_reason_tx),
            // Production-readiness §6: forward the correlation id
            // (same rationale as the non-streaming handler above).
            request_id: Some(correlation_id.to_string()),
        })
        .map_err(|e| map_engine_send_error(&e))?;

    // Block briefly until the engine assigns the seq_id. The
    // engine's run loop drains messages synchronously in the same
    // step that handles AddRequest, so under normal load this
    // resolves within microseconds; we cap with a short timeout
    // so a stalled engine doesn't block the HTTP handler forever
    // (the engine is on a dedicated thread; if it's wedged, the
    // whole server is wedged — but failing fast at the handler
    // is still better than hanging).
    let seq_id: vllm_traits::SeqId =
        match tokio::time::timeout(std::time::Duration::from_secs(1), seq_id_rx).await {
            Ok(Ok(id)) => id,
            Ok(Err(_)) | Err(_) => return Err(engine_unavailable_error()),
        };
    // If the engine rejected admission (empty prompt), `seq_id`
    // is the sentinel 0. We still stream — the engine closes the
    // response_tx promptly — but the cancel guard below will not
    // send CancelRequest for sentinel 0 since `cancel_request`
    // returns false on unknown ids anyway.

    // Drop guard: when axum drops this Sse stream (client
    // disconnect, connection error, server shutdown), send
    // CancelRequest so the engine releases KV blocks. We store
    // the seq_id in an Atomic so the guard can read it without
    // holding a &mut into the inner stream state.
    let cancel_guard = std::sync::Arc::new(CancelOnDrop {
        engine_tx: state.engine_tx.clone(),
        seq_id: std::sync::atomic::AtomicU64::new(seq_id),
        fired: std::sync::atomic::AtomicBool::new(false),
        request_id: request_id.clone(),
    });

    let tokenizer = state.tokenizer;

    // `unfold` can only yield one event per call. End-of-stream needs
    // to deliver TWO OpenAI events (a final `ChatChunk` with the real
    // `finish_reason`, then the `[DONE]` sentinel) and then close the
    // body — so the state machine below uses a 3-phase terminal:
    // `Streaming` → `EmitDoneSentinel` → `Done`. Pre-fix, both the
    // final chunk and `[DONE]` were crammed into a single SSE `data:`
    // field (`"{json}\n\n[DONE]"`), which strict SSE / OpenAI SDK
    // clients do not parse correctly. See
    // `docs/technical-due-diligence/architecture-performance.md` §5.1.3.
    //
    // We don't race `reason_rx` against `rx.recv()` because the engine
    // code (`finalize_finished` in `engine/lifecycle.rs`) sends the
    // reason BEFORE dropping the response channel — so by the time
    // `rx.recv()` returns `None`, the reason is already in the oneshot
    // and `reason_rx.await` resolves immediately.

    let stream = stream::unfold(
        (
            response_rx,
            cancel_guard,
            Some(finish_reason_rx),
            Terminal::Streaming,
            // incremental UTF-8-safe decoder for this stream.
            vllm_model::tokenizer::StreamingDecoder::new(),
            // completion-token counter feeding the
            // `include_usage` chunk, incremented once per sampled token.
            0usize,
            // OpenAI emits `role` only on the first delta chunk;
            // later chunks carry "" (matches the n>1 first_emitted convention).
            false,
        ),
        move |(
            mut rx,
            cancel_guard,
            mut reason_rx_opt,
            mut terminal,
            mut decoder,
            mut completion_tokens,
            mut role_emitted,
        )| {
            let tokenizer = tokenizer.clone();
            let model = model.clone();
            let request_id = request_id.clone();
            let completion_id = completion_id.clone();
            let start = start;
            async move {
                match terminal {
                    Terminal::Done => {
                        // Stream fully terminated on the previous
                        // call; close the HTTP body now.
                        None
                    }
                    Terminal::EmitUsage => {
                        // OpenAI streaming-usage
                        // contract — one final chunk with `choices: []` and
                        // the real usage, emitted AFTER the finish_reason
                        // chunk and BEFORE `[DONE]`.
                        let usage_chunk = ChatChunk::new_usage_chunk(
                            completion_id.clone(),
                            model.clone(),
                            created,
                            Usage::new(prompt_tokens_len, completion_tokens),
                        );
                        let usage_payload = serde_json::to_string(&usage_chunk)
                            // invariant: ChatChunk is a plain serde-derived struct with no failing
                            // serialize path.
                            .expect("Failed to serialize chat chunk");
                        terminal = Terminal::EmitDoneSentinel;
                        Some((
                            Ok::<Event, Infallible>(Event::default().data(usage_payload)),
                            (
                                rx,
                                cancel_guard,
                                reason_rx_opt,
                                terminal,
                                decoder,
                                completion_tokens,
                                role_emitted,
                            ),
                        ))
                    }
                    Terminal::EmitDoneSentinel => {
                        // Final chunk already emitted with the real
                        // finish_reason; now emit the [DONE] sentinel
                        // as its own SSE event so strict clients can
                        // detect end-of-stream.
                        terminal = Terminal::Done;
                        Some((
                            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                            (
                                rx,
                                cancel_guard,
                                reason_rx_opt,
                                terminal,
                                decoder,
                                completion_tokens,
                                role_emitted,
                            ),
                        ))
                    }
                    Terminal::Streaming => {
                        if let Some(sampled) = rx.recv().await {
                            // Count every received sampled token (the
                            // engine sent exactly the generated tokens;
                            // text-skipped ones still were generated).
                            completion_tokens += 1;
                            let text = decoder.push(&tokenizer, sampled.token);
                            // OpenAI sends `role` only on the
                            // stream's FIRST chunk; subsequent chunks carry
                            // an empty role string (the n > 1 path already
                            // applies this via `first_emitted`).
                            let role = if role_emitted {
                                String::new()
                            } else {
                                "assistant".to_string()
                            };
                            role_emitted = true;
                            if should_skip_token_text(&tokenizer, &text) {
                                // emit a well-formed chunk with
                                // empty content instead of a bare `data: `
                                // SSE event. The n>1 parallel path already
                                // emits `{"delta": {"content": ""}}`; a raw
                                // empty data line is not valid OpenAI JSON
                                // streaming and strict clients reject it.
                                let chunk = ChatChunk::new(
                                    completion_id.clone(),
                                    model.clone(),
                                    created,
                                    ChatChunkChoice {
                                        index: 0,
                                        delta: ChatMessage {
                                            role,
                                            content: String::new(),
                                            name: None,
                                        },
                                        finish_reason: None,
                                        logprobs: None,
                                    },
                                );
                                let sse_payload = serde_json::to_string(&chunk)
                                    // invariant: ChatChunk is a plain serde-derived struct with no
                                    // failing serialize path.
                                    .expect("Failed to serialize chat chunk");
                                return Some((
                                    Ok::<Event, Infallible>(Event::default().data(sse_payload)),
                                    (
                                        rx,
                                        cancel_guard,
                                        reason_rx_opt,
                                        terminal,
                                        decoder,
                                        completion_tokens,
                                        role_emitted,
                                    ),
                                ));
                            }
                            // P36 v0.3 wire-type follow-up engine
                            // wire-through: each intermediate chunk
                            // carries exactly one logprob entry (the
                            // sampled token) when the request asked
                            // for logprobs. The accumulator in
                            // `ChatChoice::logprobs` is rebuilt on
                            // the client side by concatenating every
                            // chunk's `content[]` arrays.
                            let chunk = ChatChunk::new(
                                completion_id.clone(),
                                model.clone(),
                                created,
                                ChatChunkChoice {
                                    index: 0,
                                    delta: ChatMessage {
                                        role,
                                        content: text,
                                        name: None,
                                    },
                                    finish_reason: None,
                                    logprobs: build_chat_choice_logprobs(
                                        &tokenizer,
                                        std::slice::from_ref(&sampled),
                                        req.logprobs,
                                        req.top_logprobs,
                                    ),
                                },
                            );
                            let sse_payload = serde_json::to_string(&chunk)
                                // invariant: ChatChunk is a plain serde-derived struct with no
                                // failing serialize path.
                                .expect("Failed to serialize chat chunk");
                            Some((
                                Ok(Event::default().data(sse_payload)),
                                (
                                    rx,
                                    cancel_guard,
                                    reason_rx_opt,
                                    terminal,
                                    decoder,
                                    completion_tokens,
                                    role_emitted,
                                ),
                            ))
                        } else {
                            // even a zero-token stream carries
                            // `role` on its first (possibly only) delta —
                            // the finish chunk inherits "assistant" when no
                            // token chunk preceded it.
                            let role = if role_emitted {
                                String::new()
                            } else {
                                "assistant".to_string()
                            };
                            role_emitted = true;
                            // Channel closed by the engine. Block on
                            // the reason oneshot — the engine sends
                            // the reason before closing the channel,
                            // so this resolves immediately. If the
                            // engine skipped finalize for some reason,
                            // fall back to `"stop"`.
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
                            // flush any held-back bytes (a
                            // partial char that never completed) so they
                            // reach the client instead of vanishing with
                            // the channel close.
                            let tail = decoder.flush(&tokenizer);
                            if !tail.is_empty() {
                                // Emit the tail as a normal content chunk;
                                // the channel stays closed so the NEXT
                                // unfold call takes this same branch and
                                // emits the finish chunk.
                                let tail_chunk = ChatChunk::new(
                                    completion_id.clone(),
                                    model.clone(),
                                    created,
                                    ChatChunkChoice {
                                        index: 0,
                                        delta: ChatMessage {
                                            role,
                                            content: tail,
                                            name: None,
                                        },
                                        finish_reason: None,
                                        logprobs: None,
                                    },
                                );
                                let tail_payload = serde_json::to_string(&tail_chunk)
                                    // invariant: ChatChunk is a plain serde-derived struct with no
                                    // failing serialize path.
                                    .expect("Failed to serialize chat chunk");
                                return Some((
                                    Ok(Event::default().data(tail_payload)),
                                    (
                                        rx,
                                        cancel_guard,
                                        reason_rx_opt,
                                        terminal,
                                        decoder,
                                        completion_tokens,
                                        role_emitted,
                                    ),
                                ));
                            }
                            cancel_guard.disarm();
                            let chunk = ChatChunk::new(
                                completion_id.clone(),
                                model.clone(),
                                created,
                                ChatChunkChoice {
                                    index: 0,
                                    delta: ChatMessage {
                                        role,
                                        content: String::new(),
                                        name: None,
                                    },
                                    finish_reason: Some(reason_string.to_string()),
                                    // Final chunk: no logprob entry
                                    // (no token was sampled on this
                                    // chunk — it just signals
                                    // `finish_reason`). We omit the
                                    // field entirely via the
                                    // `skip_serializing_if` annotation
                                    // so the JSON stays minimal.
                                    logprobs: None,
                                },
                            );
                            let sse_payload = serde_json::to_string(&chunk)
                                // invariant: ChatChunk is a plain serde-derived struct with no
                                // failing serialize path.
                                .expect("Failed to serialize chat chunk");
                            tracing::info!(
                                request_id = %request_id,
                                duration_ms = %u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                                "Streaming request completed"
                            );
                            // Emit the final chunk now; the NEXT call
                            // emits the include_usage chunk (if
                            // requested), then [DONE], then None.
                            terminal = if include_usage {
                                Terminal::EmitUsage
                            } else {
                                Terminal::EmitDoneSentinel
                            };
                            Some((
                                Ok(Event::default().data(sse_payload)),
                                (
                                    rx,
                                    cancel_guard,
                                    reason_rx_opt,
                                    terminal,
                                    decoder,
                                    completion_tokens,
                                    role_emitted,
                                ),
                            ))
                        }
                    }
                }
            }
        },
    );

    // The Sse stream holds the only strong reference to
    // cancel_guard at this point. When the client disconnects,
    // axum drops the Sse, the unfold state (which keeps a clone)
    // is dropped, and the LAST remaining cancel_guard is
    // dropped — firing CancelRequest. The natural-completion
    // path explicitly disarms the guard before returning the
    // final chunk so we don't double-cancel.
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

/// Drop guard that sends `EngineMessage::CancelRequest` for its
/// captured `seq_id` when the last strong reference is dropped,
/// unless [`CancelOnDrop::disarm`] has been called.
///
/// Production-readiness recommendation: when an SSE client
/// disconnects mid-stream, axum drops the response stream;
/// without a guard, the engine keeps generating tokens for a
/// caller that has already gone away, wasting GPU cycles and
/// holding KV blocks until natural completion or `max_tokens`.
pub(crate) struct CancelOnDrop {
    pub(crate) engine_tx: crate::api::EngineHandle,
    pub(crate) seq_id: std::sync::atomic::AtomicU64,
    pub(crate) fired: std::sync::atomic::AtomicBool,
    pub(crate) request_id: String,
}

impl CancelOnDrop {
    /// Mark this guard as a no-op. Call this once the stream has
    /// reached its natural completion (the engine closed
    /// `response_tx` and we sent `[DONE]`), so the Drop impl
    /// doesn't issue a redundant `CancelRequest`.
    pub(crate) fn disarm(&self) {
        self.fired.store(true, std::sync::atomic::Ordering::Release);
    }

    fn seq_id(&self) -> vllm_traits::SeqId {
        self.seq_id.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.fired.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let seq_id = self.seq_id();
        if seq_id == 0 {
            // Sentinel from a rejected admission (e.g. empty prompt).
            // The engine never admitted the sequence, so there is
            // nothing to cancel.
            return;
        }
        // Best-effort: `try_send` because the engine mailbox may
        // already be closed during shutdown. Failing here just
        // means the engine was torn down first, which is fine.
        let _ = self
            .engine_tx
            .try_send(vllm_core::types::EngineMessage::CancelRequest { seq_id });
        tracing::info!(
            request_id = %self.request_id,
            seq_id,
            "Streaming client disconnected; engine sequence cancelled"
        );
    }
}

/// Non-streaming variant of `/v1/chat/completions`.
///
/// Delegates to [`handle_chat`] (which validates the request, builds
/// the prompt, collects all tokens, and assembles a [`ChatResponse`])
/// and wraps the result in a JSON HTTP response.
///
/// # Errors
///
/// See [`handle_chat`] — same error contract.
async fn non_stream_chat_completion(
    state: ApiState,
    correlation_id: &str,
    req: ChatRequest,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // P39 n > 1 dispatch (Task 6): when the user asks for `n > 1`,
    // spawn N parallel candidates via [`run_n_parallel_chat`] and
    // assemble all N `ChatChoice`s into the response. The validator
    // has already rejected `n > MAX_N` (8) and `n < 1` (Task 1,
    // spec §4.6.1) so we only fire this branch for valid `n > 1`.
    //
    // **Why pre-build `prompt_tokens` here:** every candidate shares
    // the same prompt + sampling params (except for the seed, which
    // is derived per-candidate inside the populator). Building the
    // prompt + tokenizing once and forwarding `prompt_tokens` to N
    // candidates is cheaper than asking each candidate to rebuild
    // the prompt string + tokenize. The completions path does the
    // same in the `completions()` handler (Task 4).
    //
    // **Why we still call [`handle_chat`] for `n = 1` / `None`:** the
    // existing single-shot path is unchanged — `handle_chat` already
    // does prompt-building + tokenization + context-length gating +
    // engine submission + response assembly end-to-end. Refactoring
    // it to share the prompt-building step would be a much larger
    // diff; for Task 6 we only need `n > 1` to work, so we pay a
    // small amount of duplication (prompt-building for n > 1 is
    // ~45 lines) in exchange for zero churn on the dominant path.
    if req.n.unwrap_or(1) > 1 {
        let template = ChatTemplate::for_architecture(state.architecture);
        let prompt = build_prompt_from_messages(template, &req.messages);
        let prompt_tokens = state.tokenizer.encode(&prompt);
        let prompt_tokens_len = prompt_tokens.len();
        let max_tokens = usize::try_from(req.max_tokens.unwrap_or(100)).unwrap_or(100);

        // Production-readiness §4: same context-length gate as
        // handle_chat — `n > 1` gets a 400, not a hung scheduler.
        check_context_length(prompt_tokens_len, max_tokens, state.max_model_len)?;

        let response = run_n_parallel_chat(
            state,
            req,
            prompt_tokens,
            prompt_tokens_len,
            max_tokens,
            correlation_id,
        )
        .await?;
        return Ok(Json(response).into_response());
    }

    let response = handle_chat(&state, correlation_id, req).await?;
    Ok(Json(response).into_response())
}

/// Build the standard `engine_unavailable` `(StatusCode, Json<ErrorResponse>)`
/// pair returned when the engine channel is closed at request time.
pub(crate) fn engine_unavailable_error() -> (axum::http::StatusCode, Json<ErrorResponse>) {
    (
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse::with_code(
            "Engine unavailable",
            "server_error",
            "engine_unavailable",
        )),
    )
}

/// REL-01: build the standard `engine_overloaded` error returned when
/// the bounded engine mailbox is saturated. Clients should treat
/// this as retryable with backoff (the message explicitly suggests
/// `Retry-After`-style behavior).
pub(crate) fn engine_overloaded_error() -> (axum::http::StatusCode, Json<ErrorResponse>) {
    (
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse::with_code(
            "Engine overloaded; retry with backoff",
            "server_error",
            "engine_overloaded",
        )),
    )
}

// Unit tests are extracted to `tests.rs` to keep this handler file
// under the 800-line soft cap. The sibling covers the request
// validation + prompt-rendering paths; handler-level integration
// tests live under `tests/`.
#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests;
