//! Unit tests for the `OpenAI` `/v1/chat/completions` endpoint.
//! Exercises the request-validation and prompt-rendering paths that
//! do not require a live engine channel. The handler-level integration
//! tests (token streaming, error mapping) live in `tests/handlers.rs`.
use super::*;
use axum::http::StatusCode;
use vllm_model::tokenizer::Tokenizer;

/// an unknown-context model (no `max_position_embeddings`, no
/// `--max-model-len`) must NOT accept an unbounded `max_tokens`. Before the
/// fix, `check_context_length` returned `Ok(())` when `max_model_len` was
/// `None`, so `max_tokens = i64::MAX` passed every validator and the engine
/// grew the sequence's token list forever — holding the scheduler thread and
/// OOM-ing the process. The request is now rejected with a 400 and a
/// `context_length_exceeded` code.
#[test]
fn test_check_context_length_rejects_unbounded_max_tokens_without_model_len() {
    let err = check_context_length(10, i64::MAX as usize, None).unwrap_err();
    assert_eq!(err.0, StatusCode::BAD_REQUEST);

    let err = check_context_length(10, 1_000_000, None).unwrap_err();
    assert_eq!(err.0, StatusCode::BAD_REQUEST);

    // A bounded request is fine even with no known context...
    assert!(check_context_length(10, 8192, None).is_ok());
    assert!(check_context_length(10, 100, None).is_ok());

    // ...and an explicit max_model_len restores the normal context gate
    // (prompt + max_tokens must fit), applying whether or not a ceiling would
    // otherwise apply.
    assert!(check_context_length(10, 100, Some(8192)).is_ok());
    let err = check_context_length(10, 9000, Some(8192)).unwrap_err();
    assert_eq!(err.0, StatusCode::BAD_REQUEST);
    assert!(
        check_context_length(10, 900_000, Some(1_000_000)).is_ok(),
        "an explicit max_model_len must win over the ceiling (900k fits a 1M context)"
    );
}

fn test_tokenizer() -> Tokenizer {
    Tokenizer::new()
}

#[test]
fn test_should_skip_token_text_empty() {
    let tokenizer = test_tokenizer();
    assert!(should_skip_token_text(&tokenizer, ""));
}

#[test]
fn test_should_skip_token_text_eos() {
    let tokenizer = test_tokenizer();
    assert!(should_skip_token_text(&tokenizer, "<|endoftext|>"));
}

#[test]
fn test_should_skip_token_text_im_end() {
    let tokenizer = test_tokenizer();
    assert!(should_skip_token_text(&tokenizer, "<|im_end|>"));
}

#[test]
fn test_should_skip_token_text_im_start() {
    let tokenizer = test_tokenizer();
    assert!(should_skip_token_text(&tokenizer, "<|im_start|>"));
}

#[test]
fn test_should_skip_token_text_normal() {
    let tokenizer = test_tokenizer();
    assert!(!should_skip_token_text(&tokenizer, "hello"));
    assert!(!should_skip_token_text(&tokenizer, "gypt"));
    assert!(!should_skip_token_text(&tokenizer, " world"));
}

/// Regression: the single-shot streaming path must emit a
/// well-formed JSON chunk (empty content) for skipped tokens instead of a
/// bare `data: ` SSE event. Pin the wire shape the skipped-token branch now
/// produces: valid JSON with `choices[0].delta.content == ""`.
#[test]
fn test_skipped_token_chunk_is_valid_json_with_empty_content() {
    let chunk = ChatChunk::new(
        "chatcmpl-9b2c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e".to_string(),
        "test-model".to_string(),
        1_700_000_000,
        ChatChunkChoice {
            index: 0,
            delta: ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                name: None,
            },
            finish_reason: None,
            logprobs: None,
        },
    );
    let json = serde_json::to_string(&chunk).expect("chunk must serialize");
    let parsed: serde_json::Value =
        serde_json::from_str(&json).expect("skipped-token SSE data must be valid JSON");
    assert_eq!(
        parsed["choices"][0]["delta"]["content"],
        serde_json::Value::String(String::new()),
        "skipped-token chunk must carry empty content"
    );
    assert_eq!(
        parsed["choices"][0]["delta"]["role"],
        serde_json::Value::String("assistant".to_string())
    );
}

/// `ChatChunk` constructors must carry the caller-supplied
/// stream-epoch `created` verbatim. The struct's doc promises "Unix
/// timestamp at the start of the stream" (types.rs:677), so stamping a
/// fresh `unix_now_secs()` per chunk lets finish/usage chunks drift from
/// the request start across a second boundary — the n > 1 path already
/// captured one `created` for its consolidated chunk while the
/// per-token/usage chunks used their own now-times. Both constructors now
/// REQUIRE the value so no call site can reintroduce per-chunk timestamps.
#[test]
fn test_chat_chunk_constructors_carry_supplied_created() {
    let created: i64 = 1_750_000_000;

    let chunk = ChatChunk::new(
        "chatcmpl-9b2c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e".to_string(),
        "test-model".to_string(),
        created,
        ChatChunkChoice {
            index: 0,
            delta: ChatMessage {
                role: "assistant".to_string(),
                content: "hi".to_string(),
                name: None,
            },
            finish_reason: None,
            logprobs: None,
        },
    );
    assert_eq!(
        chunk.created, created,
        "new() must carry the supplied stream-epoch created, not a fresh now()"
    );

    let usage_chunk = ChatChunk::new_usage_chunk(
        "chatcmpl-9b2c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e".to_string(),
        "test-model".to_string(),
        created,
        Usage::new(12, 4),
    );
    assert_eq!(
        usage_chunk.created, created,
        "new_usage_chunk() must carry the supplied stream-epoch created, not a fresh now()"
    );
}

#[test]
fn test_clean_completion_text_removes_eos() {
    let tokenizer = test_tokenizer();
    let result = clean_completion_text(&tokenizer, "gyptabo<|endoftext|>");
    assert_eq!(result, "gyptabo");
}

#[test]
fn test_clean_completion_text_removes_im_end() {
    let tokenizer = test_tokenizer();
    let result = clean_completion_text(&tokenizer, "hi<|im_end|>world");
    assert_eq!(result, "hiworld");
}

#[test]
fn test_clean_completion_text_removes_all_special() {
    let tokenizer = test_tokenizer();
    let result = clean_completion_text(&tokenizer, "hello<|endoftext|><|im_end|><|im_start|>world");
    assert_eq!(result, "helloworld");
}

#[test]
fn test_clean_completion_text_trims_whitespace() {
    let tokenizer = test_tokenizer();
    let result = clean_completion_text(&tokenizer, "  hello  ");
    assert_eq!(result, "hello");
}

fn create_test_request(model: &str, messages: Vec<ChatMessage>) -> ChatRequest {
    ChatRequest {
        stream_options: None,
        model: model.to_string(),
        messages,
        temperature: None,
        top_p: None,
        max_tokens: Some(100),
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
fn test_validate_chat_request_valid() {
    let req = create_test_request(
        "test-model",
        vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
            name: None,
        }],
    );
    assert!(validate_chat_request(&req).is_ok());
}

#[test]
fn test_validate_chat_request_empty_model() {
    let req = create_test_request(
        "",
        vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
            name: None,
        }],
    );
    let result = validate_chat_request(&req);
    assert!(result.is_err());
    let (status, _) = result.unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[test]
fn test_validate_chat_request_empty_messages() {
    let req = create_test_request("test-model", vec![]);
    let result = validate_chat_request(&req);
    assert!(result.is_err());
    let (status, _) = result.unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// an empty message content must be rejected,
/// mirroring sync completions' `req.prompt.is_empty()` -> 400. Pre-fix
/// `validate_chat_request` never inspected `content`, so
/// `messages: [{role:"user", content:""}]` passed validation and yielded
/// a 200 with an empty assistant message (silent empty output the sync
/// endpoint's empty-prompt contract forbids).
#[test]
fn test_validate_chat_request_rejects_empty_content() {
    let req = create_test_request(
        "test-model",
        vec![ChatMessage {
            role: "user".to_string(),
            content: String::new(),
            name: None,
        }],
    );
    let result = validate_chat_request(&req);
    assert!(result.is_err());
    let (status, _) = result.unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// an empty content anywhere in the list must
/// fail the whole request (a single empty message poisons the prompt —
/// same all-or-nothing contract as the batch empty-prompt rejection).
#[test]
fn test_validate_chat_request_rejects_any_empty_content_in_list() {
    let req = create_test_request(
        "test-model",
        vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are helpful".to_string(),
                name: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: String::new(),
                name: None,
            },
        ],
    );
    let result = validate_chat_request(&req);
    assert!(result.is_err());
    let (status, _) = result.unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// the `role` field is a free `String` today, and
/// every chat template silently drops any role outside
/// {system, user, assistant, tool} (`_ => {}` in `chat_template.rs`).
/// An unknown role is therefore silent data loss wrapped in a 200 OK — the
/// caller believes their message participated in the prompt. Reject at the
/// boundary so nothing is silently dropped.
#[test]
fn test_validate_chat_request_rejects_unknown_role() {
    let req = create_test_request(
        "test-model",
        vec![ChatMessage {
            role: "developer".to_string(),
            content: "Please be nice".to_string(),
            name: None,
        }],
    );
    let result = validate_chat_request(&req);
    assert!(result.is_err());
    let (status, _) = result.unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// malformed roles like a typo (`"syste"`) or an
/// injected space (`"user "`) must be caught at the boundary — they would
/// otherwise render as nothing (silent drop) or, worse, text-injection into
/// the rendered prompt shape.
#[test]
fn test_validate_chat_request_rejects_malformed_role() {
    for role in ["user ", "SYSTEM", "syste", "assist"] {
        let req = create_test_request(
            "test-model",
            vec![ChatMessage {
                role: role.to_string(),
                content: "hi".to_string(),
                name: None,
            }],
        );
        let result = validate_chat_request(&req);
        assert!(
            result.is_err(),
            "role {role:?} must be rejected, got accepted"
        );
        let (status, _) = result.unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}

/// the four `OpenAI` roles must remain accepted.
#[test]
fn test_validate_chat_request_accepts_valid_roles() {
    for role in ["system", "user", "assistant", "tool"] {
        let req = create_test_request(
            "test-model",
            vec![ChatMessage {
                role: role.to_string(),
                content: "hi".to_string(),
                name: None,
            }],
        );
        assert!(
            validate_chat_request(&req).is_ok(),
            "role {role:?} must be accepted"
        );
    }
}

#[test]
fn test_build_prompt_from_messages_user_only() {
    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: "Hello".to_string(),
        name: None,
    }];
    let prompt = build_prompt_from_messages(ChatTemplate::ChatMl, &messages);
    assert_eq!(
        prompt,
        "<|endoftext|><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn test_build_prompt_from_messages_system_and_user() {
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "You are helpful".to_string(),
            name: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: "Hi".to_string(),
            name: None,
        },
    ];
    let prompt = build_prompt_from_messages(ChatTemplate::ChatMl, &messages);
    assert_eq!(
        prompt,
        "<|endoftext|><|im_start|>system\nYou are helpful<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn test_build_prompt_from_messages_with_assistant() {
    let messages = vec![
        ChatMessage {
            role: "user".to_string(),
            content: "Hi".to_string(),
            name: None,
        },
        ChatMessage {
            role: "assistant".to_string(),
            content: "Hello!".to_string(),
            name: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: "How are you?".to_string(),
            name: None,
        },
    ];
    let prompt = build_prompt_from_messages(ChatTemplate::ChatMl, &messages);
    assert_eq!(
        prompt,
        "<|endoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n"
    );
}

// =============================================================================
// P39 v0.x wire-type engine wire-through — unit tests for
// `build_chat_choice`. Pin the per-candidate ChatChoice assembly
// contract (index mapping, finish_reason string, role/content split,
// logprobs pass-through) so future refactors (e.g. switching to a
// length-penalty variant, dropping the `name: None` field) trip the
// suite.
// =============================================================================

fn chat_sampled(token: vllm_traits::TokenId, logprob: f32) -> vllm_traits::SampledToken {
    vllm_traits::SampledToken {
        token,
        logprob,
        top_logprobs: Vec::new(),
    }
}

#[test]
fn test_build_chat_choice_index_zero_for_first_candidate() {
    // P39: candidate 0's ChatChoice.index must be 0 (matches
    // OpenAI's 0-based convention for `n > 1` responses).
    let tokenizer = test_tokenizer();
    let tokens = vec![chat_sampled(10, -1.0)];
    let choice = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Stop,
        0,
        None,
        None,
    );
    assert_eq!(choice.index, 0);
}

#[test]
fn test_build_chat_choice_index_n_for_later_candidate() {
    // P39: candidate i's ChatChoice.index must be i (matches
    // OpenAI's 0-based convention). Pin with i = 5 to confirm
    // the index is forwarded verbatim (not clamped to 0..2 or
    // similar default-path artifact).
    let tokenizer = test_tokenizer();
    let tokens = vec![chat_sampled(20, -0.5)];
    let choice = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Length,
        5,
        None,
        None,
    );
    assert_eq!(choice.index, 5);
}

#[test]
fn test_build_chat_choice_finish_reason_length_maps_to_length_string() {
    // P39: each candidate's `finish_reason` MUST be the OpenAI
    // wire string ("length" or "stop") matching the engine's
    // `FinishReason`. Mirrors the single-shot `handle_chat` mapping
    // — keeps chat + chat-n consistent.
    let tokenizer = test_tokenizer();
    let tokens = vec![chat_sampled(10, -1.0)];
    let choice = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Length,
        0,
        None,
        None,
    );
    assert_eq!(choice.finish_reason.as_deref(), Some("length"));
}

#[test]
fn test_build_chat_choice_finish_reason_stop_and_cancelled_map_to_stop_string() {
    // P39: BOTH `FinishReason::Stop` AND `FinishReason::Cancelled`
    // map to the OpenAI wire string `"stop"`. Cancellation is an
    // internal detail — the client only sees `"stop"`. Pin both
    // cases explicitly so a future refactor that distinguishes them
    // in the wire shape trips the suite (and we'd want a spec
    // change before that).
    let tokenizer = test_tokenizer();
    let tokens = vec![chat_sampled(10, -1.0)];

    let choice_stop = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Stop,
        0,
        None,
        None,
    );
    assert_eq!(choice_stop.finish_reason.as_deref(), Some("stop"));

    let choice_cancelled = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Cancelled,
        0,
        None,
        None,
    );
    assert_eq!(
        choice_cancelled.finish_reason.as_deref(),
        Some("stop"),
        "Cancelled must map to 'stop' on the wire (internal detail)"
    );
}

#[test]
fn test_build_chat_choice_role_is_assistant_and_logprobs_omitted_when_not_asked() {
    // P39: chat-specific response shape — each ChatChoice has
    // `message: { role: "assistant", content }` (NOT `text` like
    // completions). Pin both:
    // 1. `message.role` is always "assistant".
    // 2. `logprobs` is `None` when the request did NOT ask for
    //    logprobs (OpenAI spec: omit the field unless asked).
    let tokenizer = test_tokenizer();
    let tokens = vec![chat_sampled(10, -1.0), chat_sampled(11, -1.0)];
    let choice = build_chat_choice(
        &tokenizer,
        &tokens,
        vllm_traits::FinishReason::Stop,
        2,
        None, // logprobs NOT requested
        None,
    );
    assert_eq!(choice.message.role, "assistant");
    assert!(
        choice.logprobs.is_none(),
        "logprobs must be None when req.logprobs != Some(true); got {:?}",
        choice.logprobs
    );
    // `message.name` is None (OpenAI chat completion messages do
    // not carry a `name` for assistant replies — it's a user-side
    // convention only).
    assert!(choice.message.name.is_none());
}

/// A token with NO finite probability must suppress the payload, because
/// `-inf` cannot be represented in JSON.
///
/// This is the case that keeps the suppression alive now that speculative
/// drafts carry real logprobs. `serde_json` renders a non-finite `f32` as
/// `null` (verified: `json!({"logprob": f32::NEG_INFINITY})` serialises to
/// `{"logprob":null}`), which would violate the `logprob: number` contract
/// and hand strict clients a type error. Suppressing the payload is a visible
/// absence; emitting `null` is a malformed value, and inventing a number
/// would be worse than either.
///
/// The reachable producer is a backend that returns no usable logits at all
/// (all `-inf`), where there is genuinely no distribution to report.
#[test]
fn test_chat_choice_logprobs_suppressed_for_a_token_with_no_probability() {
    let tokenizer = test_tokenizer();
    // A long, otherwise-perfectly-good sequence: only the LAST step is
    // degenerate. The whole payload still has to go, because one entry
    // cannot satisfy the numeric contract.
    let mut sampled: Vec<vllm_traits::SampledToken> = (0..8)
        .map(|i| chat_sampled(10 + i, -0.5 - (i as f32)))
        .collect();
    sampled.push(chat_sampled(99, f32::NEG_INFINITY));

    assert!(
        contains_speculative_placeholder(&sampled),
        "a non-finite logprob with no alternatives is the placeholder marker"
    );
    let suppressed = build_chat_choice_logprobs(&tokenizer, &sampled, Some(true), Some(2));
    assert!(
        suppressed.is_none(),
        "a -inf logprob must not reach the wire: serde_json would render it \
         as `null`, breaking the `logprob: number` contract"
    );

    // Sanity: with that one token removed the SAME data renders fine, so the
    // suppression really is about the non-finite value and not the content.
    let healthy = &sampled[..8];
    assert!(build_chat_choice_logprobs(&tokenizer, healthy, Some(true), Some(2)).is_some());
}

#[test]
fn test_chat_choice_logprobs_suppressed_for_a_placeholder_token() {
    // A token whose logprob was never computed is marked with a non-finite
    // value, and the HTTP layer then suppresses `logprobs` for the whole
    // sequence rather than emit a fabricated number. Pin that both at the
    // builder level and via `contains_speculative_placeholder`.
    //
    // Note this is now a DEFENSIVE path: `verify_draft_tokens_logits` no
    // longer emits that marker for speculative-accepted drafts (they carry
    // their real logprob, pinned by
    // `engine::spec_dispatch::tests::accepted_drafts_carry_a_real_logprob_not_a_placeholder`).
    // The trigger that remains is the degenerate "target returned no logits"
    // arm, which is what this test still guards.
    let tokenizer = test_tokenizer();
    let real = chat_sampled(10, -1.5);
    let placeholder = vllm_traits::SampledToken {
        token: 11,
        logprob: f32::NEG_INFINITY,
        top_logprobs: Vec::new(),
    };

    // Builder: presence of the placeholder suppresses the whole payload.
    let suppressed = build_chat_choice_logprobs(
        &tokenizer,
        &[real.clone(), placeholder.clone()],
        Some(true),
        None,
    );
    assert!(
        suppressed.is_none(),
        "logprobs must be suppressed when a speculative draft placeholder is in the stream"
    );

    // Helper-level guards: normal and mock (finite 0.0) tokens do NOT
    // trip it — only the non-finite placeholder marker does.
    assert!(!contains_speculative_placeholder(&[
        real.clone(),
        chat_sampled(12, -2.0)
    ]));
    assert!(
        !contains_speculative_placeholder(&[chat_sampled(13, 0.0)]),
        "a finite mock/real logprob of 0.0 must NOT be suppressed"
    );
    assert!(
        contains_speculative_placeholder(&[real, placeholder]),
        "placeholder marker is a non-finite logprob with empty top_logprobs"
    );
}

// `map_engine_send_error` — the single funnel all nine
// engine-mailbox send sites flow through — must keep mapping `Full` →
// `503 engine_overloaded` and `Closed` → `503 engine_unavailable` after
// the observability change added `warn!` logs. Pinned so the response
// contract stays stable while the logging side effect rests alongside it.
#[test]
fn test_map_engine_send_error_full_maps_to_engine_overloaded() {
    let (tx, _rx) = tokio::sync::mpsc::channel::<vllm_core::types::EngineMessage>(1);
    // Fill the channel so the next send returns `Full`.
    let _ = tx.try_send(vllm_core::types::EngineMessage::GetMetrics {
        response_tx: tokio::sync::mpsc::unbounded_channel().0,
    });
    let err = tx
        .try_send(vllm_core::types::EngineMessage::GetMetrics {
            response_tx: tokio::sync::mpsc::unbounded_channel().0,
        })
        .expect_err("a full channel must reject the send");
    let (status, body) = map_engine_send_error(&err);
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.0.error.code.as_deref(), Some("engine_overloaded"));
}

#[test]
fn test_map_engine_send_error_closed_maps_to_engine_unavailable() {
    let (tx, rx) = tokio::sync::mpsc::channel::<vllm_core::types::EngineMessage>(1);
    drop(rx);
    let err = tx
        .try_send(vllm_core::types::EngineMessage::GetMetrics {
            response_tx: tokio::sync::mpsc::unbounded_channel().0,
        })
        .expect_err("a dropped receiver must reject the send");
    let (status, body) = map_engine_send_error(&err);
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.0.error.code.as_deref(), Some("engine_unavailable"));
}
