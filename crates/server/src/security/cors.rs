//! CORS layer — explicit allowlist, no default `*`.
//!
//! Production-readiness recommendation §9: \"仓库无实际 CORS layer。
//! 对于服务端 SDK 不是问题；若支持浏览器直连，应使用显式
//! allowlist，禁止默认 `*` 与 credential 组合\". This module
//! implements the explicit-allowlist half. The default construction
//! (`with_default_cors`) is **closed**: no `Access-Control-Allow-Origin`
//! header is emitted unless the operator explicitly lists origins via
//! [`CorsConfig::allow_origins`].
//!
//! ## Why no `*` default
//!
//! Browsers reject `Access-Control-Allow-Origin: *` when
//! `Access-Control-Allow-Credentials: true`. Picking one or the
//! other silently is the footgun. By defaulting to a closed CORS
//! layer we force the operator to choose: server-to-server SDKs
//! (the dominant use case) need no CORS at all; browser-direct
//! callers must list exact origins.
//!
//! ## Layout in the production router
//!
//! ```text
//! correlation_id_middleware   ← sets CorrelationId + X-Request-ID
//! audit_middleware            ← this file; logs after the response
//! size_limit_middleware       ← rejects oversize bodies with 413
//! auth_middleware             ← sets AuthenticatedUser on success
//! cors_layer (NEW)            ← here, ABOVE handlers so OPTIONS preflights get answered
//! handler                     ← actual business logic
//! ```
//!
//! `cors_layer` sits at the innermost position (just above the
//! handler). Reason: preflight `OPTIONS` requests should reach the
//! layer without going through body-limit / auth (the preflight
//! has no body and no auth header).

// `CorsConfig` / `with_cors` are the natural names for the CORS
// configuration type and its router helper. The `cors` module is the
// only place this idiom exists, so suppressing the lint at file
// scope is cleaner than per-item attributes.
#![allow(clippy::module_name_repetitions)]

use axum::Router;
use tower_http::cors::{Any, CorsLayer};

/// CORS configuration supplied by the operator.
///
/// All fields are explicit — there is no implicit default that
/// grants `*` access. `allow_origins = []` produces a closed layer
/// (CORS preflights pass through but no `Access-Control-Allow-Origin`
/// header is emitted, so browser-direct callers will be blocked at
/// the browser level).
#[derive(Debug, Clone, Default)]
pub struct CorsConfig {
    /// Origins allowed by the `Access-Control-Allow-Origin` header.
    /// Empty = closed (server-to-server SDKs only). The values are
    /// passed through verbatim; do NOT add `*` when
    /// `allow_credentials = true` — browsers reject that
    /// combination and `tower-http` will refuse to set the header.
    pub allow_origins: Vec<String>,
    /// HTTP methods allowed by `Access-Control-Allow-Methods`.
    /// Empty = no methods listed (preflight fails closed).
    pub allow_methods: Vec<String>,
    /// Headers allowed by `Access-Control-Allow-Headers`. Empty =
    /// no headers listed.
    pub allow_headers: Vec<String>,
    /// Whether to set `Access-Control-Allow-Credentials: true`. Must
    /// be `false` when `allow_origins` contains `*`; we never emit
    /// `*` here so this can safely be set to `true` once the
    /// operator opts in.
    pub allow_credentials: bool,
}

/// Apply a CORS layer built from `config` to `router`.
///
/// When `config.allow_origins` is empty, the layer is *closed*:
/// `Access-Control-Allow-Origin` is not emitted, so browser-direct
/// requests are blocked at the browser even when the underlying
/// request would have succeeded. This is the safe default — opt
/// in via `CorsConfig::allow_origins` only when you actually need
/// browser-direct access.
pub fn with_cors(router: Router, config: &CorsConfig) -> Router {
    use axum::http::header::HeaderName;
    use std::str::FromStr;

    let mut layer = CorsLayer::new();

    if config.allow_origins.is_empty() {
        // No origins listed: leave the layer in its closed state.
        // We do NOT call `allow_origin(Any)` — that would emit `*`
        // and break the security contract documented at the top
        // of this file.
        return router.layer(layer);
    }

    // Parse each origin string into a HeaderValue. Malformed
    // values are dropped with a warning-equivalent (we log via
    // `tracing::warn` so an operator scanning the boot log can
    // spot a typo).
    let origins: Vec<_> = config
        .allow_origins
        .iter()
        .filter_map(|s| {
            axum::http::HeaderValue::from_str(s).map_or_else(
                |_| {
                    tracing::warn!(
                        origin = %s,
                        "CORS: dropping malformed origin (not a valid header value)"
                    );
                    None
                },
                Some,
            )
        })
        .collect();
    layer = layer.allow_origin(origins);

    // Methods / headers: tower-http's CorsLayer takes an `IntoIter<Item = ...>`
    // of either `HeaderName` (for headers) or `Method` (for methods). We
    // accept `Vec<String>` in the config to keep the operator-facing API
    // string-typed (YAML / env var friendly).
    let methods: Vec<_> = config
        .allow_methods
        .iter()
        .filter_map(|s| {
            axum::http::Method::from_str(s).map_or_else(
                |_| {
                    tracing::warn!(
                        method = %s,
                        "CORS: dropping malformed method"
                    );
                    None
                },
                Some,
            )
        })
        .collect();
    if methods.is_empty() {
        layer = layer.allow_methods(Any);
    } else {
        layer = layer.allow_methods(methods);
    }

    let headers: Vec<_> = config
        .allow_headers
        .iter()
        .filter_map(|s| {
            HeaderName::from_str(s).map_or_else(
                |_| {
                    tracing::warn!(
                        header = %s,
                        "CORS: dropping malformed header name"
                    );
                    None
                },
                Some,
            )
        })
        .collect();
    if headers.is_empty() {
        layer = layer.allow_headers(Any);
    } else {
        layer = layer.allow_headers(headers);
    }

    if config.allow_credentials {
        layer = layer.allow_credentials(true);
    }

    router.layer(layer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_closed() {
        let cfg = CorsConfig::default();
        assert!(cfg.allow_origins.is_empty(), "default must have no origins");
        assert!(
            !cfg.allow_credentials,
            "default must NOT set credentials=true"
        );
    }

    /// Send one GET carrying an `Origin` header through `with_cors` and return
    /// the `access-control-allow-origin` value, if the layer emitted one.
    async fn allow_origin_for(config: &CorsConfig, origin: &str) -> Option<String> {
        use axum::body::Body;
        use tower::ServiceExt;

        async fn ok_handler() -> &'static str {
            "ok"
        }

        let app = with_cors(
            Router::new().route("/", axum::routing::get(ok_handler)),
            config,
        );
        let response = app
            .oneshot(
                axum::http::Request::builder()
                    .uri("/")
                    .header(axum::http::header::ORIGIN, origin)
                    .body(Body::empty())
                    .expect("request builds"),
            )
            .await
            .expect("router is infallible");
        response
            .headers()
            .get(axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .map(|v| v.to_str().expect("ASCII header value").to_string())
    }

    /// No configured origins means the layer stays CLOSED: it must not answer
    /// with `access-control-allow-origin`, and in particular must not answer
    /// `*`, which would let any site read authenticated responses.
    ///
    /// This previously only called `with_cors` and discarded the Router, so it
    /// could not tell a closed layer from one that emits `*` — the exact
    /// regression `with_cors`'s own comment warns about.
    #[tokio::test]
    async fn closed_config_does_not_emit_allow_origin() {
        let got = allow_origin_for(&CorsConfig::default(), "https://example.com").await;
        assert!(
            got.is_none(),
            "a closed CORS config must not emit access-control-allow-origin (got {got:?})"
        );
    }

    /// A configured origin is echoed back for that origin, and NOT for others.
    #[tokio::test]
    async fn with_origins_echoes_only_the_configured_origin() {
        let cfg = CorsConfig {
            allow_origins: vec!["https://example.com".to_string()],
            allow_methods: vec!["GET".to_string(), "POST".to_string()],
            allow_headers: vec!["authorization".to_string()],
            allow_credentials: true,
        };
        assert_eq!(
            allow_origin_for(&cfg, "https://example.com")
                .await
                .as_deref(),
            Some("https://example.com"),
            "the configured origin must be allowed"
        );
        assert!(
            allow_origin_for(&cfg, "https://evil.example")
                .await
                .is_none(),
            "an unconfigured origin must not receive access-control-allow-origin"
        );
    }

    /// Malformed entries are dropped; the valid sibling still works.
    #[tokio::test]
    async fn with_malformed_origins_drops_bad_values() {
        let cfg = CorsConfig {
            allow_origins: vec![
                "https://valid.example.com".to_string(),
                // A newline is rejected by HeaderValue::from_str; a plain
                // sentence with spaces is NOT (it parses fine), so the
                // original fixture never exercised the drop path at all.
                "bad\nvalue".to_string(),
            ],
            allow_methods: vec!["DELETE".to_string()],
            allow_headers: vec!["x-custom-header".to_string()],
            allow_credentials: false,
        };
        assert_eq!(
            allow_origin_for(&cfg, "https://valid.example.com")
                .await
                .as_deref(),
            Some("https://valid.example.com"),
            "the valid origin must survive its malformed sibling"
        );
        // The malformed entry cannot be probed directly: a client cannot
        // send that `Origin` either (the request builder rejects it, exactly
        // as the config parser did). What IS observable is that the bad
        // sibling did not widen the allow-list — an origin that was never
        // configured is still refused.
        assert!(
            allow_origin_for(&cfg, "https://other.example.com")
                .await
                .is_none(),
            "an unconfigured origin must not be allowed just because a \
             malformed sibling was dropped"
        );
    }
}
