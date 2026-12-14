// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit opt-in for capturing HTTP payloads in telemetry.

use std::fmt;
use std::future::Future;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::sync::Arc;

use serde_json::Value;
use tracing::Span;
use tracing_opentelemetry::OpenTelemetrySpanExt;

tokio::task_local! {
    static CAPTURE_ENABLED: ();
    static TRACE_CONTENT: TraceContentCapture;
}

/// Default limit in bytes for JSON inputs on model-call spans.
pub const DEFAULT_TRACE_INPUT_MAX_BYTES: NonZeroUsize = NonZeroUsize::new(128 * 1024).unwrap();
const TRACE_OUTPUT_MAX_BYTES: usize = 128 * 1024;

#[derive(Clone)]
pub(crate) struct TraceContentCapture {
    max_input_bytes: NonZeroUsize,
    redact_json: Arc<dyn Fn(String) -> String + Send + Sync>,
}

/// Enables raw HTTP body events while polling `future` on the current task.
///
/// The host must install a subscriber for `switchyard.payload` and apply its
/// own filtering, size limits, and redaction. Spawned tasks do not inherit capture.
pub async fn with_payload_capture<T>(future: impl Future<Output = T>) -> T {
    CAPTURE_ENABLED.scope((), future).await
}

pub(crate) fn record<D: fmt::Display>(phase: &'static str, body: impl FnOnce() -> D) {
    if CAPTURE_ENABLED.try_with(|_| ()).is_ok() {
        tracing::trace!(target: "switchyard.payload", phase, body = %body());
    }
}

/// Enables capture of OpenAI Responses inputs and outputs on model-call spans.
/// `redact_json` receives serialized JSON and must return valid JSON. This does not
/// enable raw payload events in logs.
pub async fn with_trace_content<T>(
    future: impl Future<Output = T>,
    redact_json: impl Fn(String) -> String + Send + Sync + 'static,
) -> T {
    with_trace_content_input_limit(future, DEFAULT_TRACE_INPUT_MAX_BYTES, redact_json).await
}

/// Enables trace content capture with a custom input limit in bytes.
/// The redactor and output limit behave as in [`with_trace_content`].
pub async fn with_trace_content_input_limit<T>(
    future: impl Future<Output = T>,
    max_input_bytes: NonZeroUsize,
    redact_json: impl Fn(String) -> String + Send + Sync + 'static,
) -> T {
    let capture = TraceContentCapture {
        max_input_bytes,
        redact_json: Arc::new(redact_json),
    };
    TRACE_CONTENT.scope(capture, future).await
}

pub(crate) fn trace_content_capture() -> Option<TraceContentCapture> {
    TRACE_CONTENT.try_with(Clone::clone).ok()
}

impl TraceContentCapture {
    pub(crate) fn record_input(&self, span: &Span, body: &Value) {
        self.record(span, "input.value", body, self.max_input_bytes.get());
    }

    pub(crate) fn record_output(&self, span: &Span, body: &Value) {
        self.record(span, "output.value", body, TRACE_OUTPUT_MAX_BYTES);
    }

    fn record(&self, span: &Span, field: &'static str, body: &Value, max_bytes: usize) {
        let mut json = BoundedJson {
            bytes: Vec::new(),
            size: 0,
            max_bytes,
        };
        if serde_json::to_writer(&mut json, body).is_ok() && json.size <= max_bytes {
            let content = (self.redact_json)(String::from_utf8(json.bytes).expect("JSON is UTF-8"));
            json.size = content.len();
            if json.size <= max_bytes {
                span.set_attribute(field, content);
                return;
            }
        }
        span.set_attribute(format!("switchyard.{field}.omitted"), "size_limit");
        span.set_attribute(
            format!("switchyard.{field}.size_bytes"),
            i64::try_from(json.size).unwrap_or(i64::MAX),
        );
    }
}

// Count the entire JSON value without buffering bytes past the capture limit.
struct BoundedJson {
    bytes: Vec<u8>,
    size: usize,
    max_bytes: usize,
}

impl Write for BoundedJson {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.size = self.size.saturating_add(buf.len());
        if self.size <= self.max_bytes {
            self.bytes.extend_from_slice(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parking_lot::Mutex;
    use tracing::field::Field;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    use super::*;

    struct Recorder(Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> Layer<S> for Recorder {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            event.record(&mut |field: &Field, value: &dyn fmt::Debug| {
                if field.name() == "body" {
                    self.0.lock().push(format!("{value:?}"));
                }
            });
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn capture_requires_opt_in_and_does_not_leak_between_tasks_or_after_cancellation() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(Recorder(Arc::clone(&events)));
        async {
            record("request", || -> &str {
                panic!("disabled capture must not evaluate the body")
            });
            tokio::join!(
                with_payload_capture(async {
                    tokio::spawn(
                        async {
                            record("request", || "spawned");
                        }
                        .with_current_subscriber(),
                    )
                    .await
                    .unwrap();
                    tokio::task::yield_now().await;
                    record("request", || "enabled");
                }),
                async {
                    tokio::task::yield_now().await;
                    record("request", || "other-task");
                },
            );
            let mut pending = Box::pin(with_payload_capture(std::future::pending::<()>()));
            assert!(futures::poll!(&mut pending).is_pending());
            drop(pending);
            record("response", || "after-cancellation");
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*events.lock(), ["enabled"]);
    }
}
