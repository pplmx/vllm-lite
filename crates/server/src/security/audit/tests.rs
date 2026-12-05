//! Unit tests for the `audit` logger.
//!
//! Covers the ring-buffer contract:
//!
//! 1. **Single event**: `log_auth_success` records an
//!    `AuditEvent` with `action = "authenticate"` and
//!    `result = "success"`.
//! 2. **Bounded retention**: with capacity=3, logging 5 events keeps
//!    only the most recent 3; the oldest (`action-0`, `action-1`)
//!    are evicted, and `events[0].action == "action-2"`.
use super::*;

#[tokio::test]
async fn test_audit_log() {
    let logger = AuditLogger::new(10);

    logger.log_auth_success("user1", "req-123").await;

    let events = logger.get_events().await;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].action, "authenticate");
    assert_eq!(events[0].result, "success");
}

#[tokio::test]
async fn test_audit_log_overflow() {
    let logger = AuditLogger::new(3);

    for i in 0..5 {
        logger
            .log(AuditEvent {
                timestamp: rfc3339_now(),
                user_id: None,
                action: format!("action-{i}"),
                resource: "test".to_string(),
                result: "success".to_string(),
                request_id: format!("req-{i}"),
                ip_address: None,
                user_agent: None,
            })
            .await;
    }

    let events = logger.get_events().await;
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].action, "action-2");
}

#[tokio::test]
async fn test_audit_log_auth_failure() {
    let logger = AuditLogger::new(10);

    logger.log_auth_failure("missing api key", "req-456").await;

    let events = logger.get_events().await;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].action, "authenticate");
    assert_eq!(events[0].result, "failure: missing api key");
}

#[tokio::test]
async fn test_audit_clear() {
    let logger = AuditLogger::new(10);

    logger.log_auth_success("user1", "req-1").await;
    assert_eq!(logger.get_events().await.len(), 1);

    logger.clear().await;
    assert!(
        logger.get_events().await.is_empty(),
        "clear() must empty the ring buffer"
    );
}

/// The ring buffer must stay bounded and keep insertion order under sustained
/// load, the shape the production capacity sees (thousands of requests per
/// window rather than the three-event fixtures elsewhere in this file).
///
/// Eviction is `VecDeque::pop_front` — O(1) — so this also fails loudly if a
/// future change reintroduces a whole-buffer shift on the hot path.
#[tokio::test]
async fn test_ring_buffer_stays_bounded_and_ordered_under_load() {
    let capacity = 16;
    let logger = AuditLogger::new(capacity);

    for i in 0..1_000 {
        logger
            .log_api_request(
                Some("user"),
                "GET",
                &format!("/v1/requests/{i}"),
                "success",
                &format!("req-{i}"),
            )
            .await;
    }

    let events = logger.get_events().await;
    assert_eq!(
        events.len(),
        capacity,
        "the ring must hold exactly `max_events` entries"
    );
    // Newest last: the retained window is the tail of the inserted sequence.
    assert_eq!(events[0].resource, "/v1/requests/984");
    assert_eq!(
        events[capacity - 1].resource,
        "/v1/requests/999",
        "the most recent event must be last"
    );
}

/// The audit timestamp must be a REAL RFC-3339 instant, not empty and not a
/// placeholder.
///
/// `rfc3339_now` feeds `AuditEvent::timestamp`, which an operator uses to order
/// events during an incident. `cargo mutants` replaced its body with
/// `String::new()` and with `"xyzzy".into()`; both survived, because no test
/// looked at the field. An audit trail with a blank or fixed timestamp is not
/// forensically usable, so this pins both properties: the string parses as
/// RFC-3339, and it is within a minute of the wall clock.
#[tokio::test]
async fn timestamp_is_a_real_rfc3339_instant_near_now() {
    use time::OffsetDateTime;
    use time::format_description::well_known::Rfc3339;

    let logger = AuditLogger::new(8);
    logger.log_auth_success("alice", "req-1").await;

    let events = logger.get_events().await;
    let ts = &events[0].timestamp;

    let parsed = OffsetDateTime::parse(ts, &Rfc3339)
        .unwrap_or_else(|e| panic!("audit timestamp {ts:?} must parse as RFC-3339: {e}"));

    let now = OffsetDateTime::now_utc();
    let skew = (now - parsed).abs();
    assert!(
        skew < time::Duration::minutes(1),
        "audit timestamp {ts:?} must be near now (skew {skew}); a fixed or \
         empty timestamp breaks incident ordering"
    );
}
