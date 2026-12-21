//! TTFT recording pins — the first *content* chunk stamps `ttft_ms`,
//! whichever channel it arrives on (Text, Thought or ToolCall).
//!
//! Regression: the stamp lived in the Text branch only, so a turn whose
//! first chunk was a thought or a tool call (93% of the SWE-350 turns)
//! recorded `ttft_ms = 0`. SWE-350 session-log review 2026-12-17.

use super::*;
use async_trait::async_trait;
use llm_trait::{Capabilities, ChatRequest, ChatStream, LlmError, LlmProvider, ProviderInfo};
use std::pin::Pin;
use std::task::{Context, Poll};

struct StubProvider;

#[async_trait]
impl LlmProvider for StubProvider {
    async fn stream(&self, _request: ChatRequest) -> Result<ChatStream, LlmError> {
        Ok(ChatStream::new(Box::pin(futures_util::stream::empty())))
    }

    async fn chat(&self, _request: ChatRequest) -> Result<llm_trait::ChatResponse, LlmError> {
        Err(LlmError::Llm("not implemented".into()))
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: "stub".to_string(),
            model: "stub".to_string(),
            version: None,
        }
    }
}

/// A stream that sleeps before yielding each chunk, so the stamp has a
/// measurable value (without it a fast loop can legitimately read 0 ms).
struct Delayed {
    chunks: Vec<AgentResult<StreamChunk>>,
    delay: std::time::Duration,
    armed: bool,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl Delayed {
    fn new(chunks: Vec<AgentResult<StreamChunk>>) -> Self {
        Self {
            chunks,
            delay: std::time::Duration::from_millis(20),
            armed: false,
            sleep: None,
        }
    }
}

impl futures_util::Stream for Delayed {
    type Item = AgentResult<StreamChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if !self.armed {
            self.armed = true;
            self.sleep = Some(Box::pin(tokio::time::sleep(self.delay)));
        }
        if let Some(sleep) = self.sleep.as_mut() {
            match sleep.as_mut().poll(cx) {
                Poll::Ready(()) => self.sleep = None,
                Poll::Pending => return Poll::Pending,
            }
        }
        if self.chunks.is_empty() {
            return Poll::Ready(None);
        }
        self.armed = false;
        Poll::Ready(Some(self.chunks.remove(0)))
    }
}

async fn run(chunks: Vec<AgentResult<StreamChunk>>) -> LlmTurnResult {
    let bus = EventBus::new(16);
    let engine = LlmEngine::new(Arc::new(StubProvider), bus.clone());
    let stream = Box::pin(Delayed::new(chunks));
    let mut rx = bus.subscribe();
    let cancel = tokio_util::sync::CancellationToken::new();
    engine
        .process_stream(
            &SessionId::new(1),
            stream,
            tracing::Span::none(),
            &mut rx,
            std::sync::Arc::new(std::sync::Mutex::new(|_e| Ok(()))),
            &cancel,
        )
        .await
        .unwrap()
}

/// Value: protects=ttft survives a Thought-first turn (deepseek-flash /
/// thinking models open in the reasoning channel). fails_when=the stamp is
/// back inside the Text branch only. why_new=SWE-350: 93% of turns had
/// ttft_ms=0.
#[tokio::test]
async fn thought_as_first_chunk_records_ttft() {
    let result = run(vec![
        Ok(StreamChunk::Thought("thinking...".into())),
        Ok(StreamChunk::Text("done".into())),
    ])
    .await;
    assert!(result.ttft_ms > 0, "a thought-started turn must stamp ttft");
    assert!(
        result.ttft_ms <= result.llm_duration_ms,
        "ttft {} must fit inside the stream duration {}",
        result.ttft_ms,
        result.llm_duration_ms
    );
}

/// Value: protects=ttft survives a ToolCall-first turn (the majority of
/// SWE-350 turns: 7386 first-tool-call logs vs 527 first-token logs).
/// fails_when=a tool-call turn leaves ttft_ms at 0.
#[tokio::test]
async fn tool_call_as_first_chunk_records_ttft() {
    let result = run(vec![
        Ok(StreamChunk::ToolCall(serde_json::json!({
            "delta": { "tool_calls": [
                { "index": 0, "id": "call_1", "function": { "name": "shell", "arguments": "{}" } }
            ] }
        }))),
        Ok(StreamChunk::Stop {
            finish_reason: Some("tool_calls".into()),
        }),
    ])
    .await;
    assert!(
        result.ttft_ms > 0,
        "a tool-call-first turn must stamp ttft, got {}",
        result.ttft_ms
    );
}

/// Value: protects=control chunks (Usage/Stop) do not count as the first
/// token — a stream that leads with usage still gets its ttft stamped at
/// the first content chunk, not at the usage chunk.
/// fails_when=Usage/Stop start the clock. why_new=the stamp moved ahead of
/// the match; the guard keeps it content-only.
#[tokio::test]
async fn usage_and_stop_chunks_do_not_stamp_ttft() {
    let result = run(vec![
        Ok(StreamChunk::Usage(llm_trait::UsageInfo {
            prompt_tokens: Some(5),
            completion_tokens: None,
            total_tokens: None,
            reasoning_tokens: None,
            cache_read_tokens: None,
            cache_creation_tokens: None,
        })),
        Ok(StreamChunk::Text("hello".into())),
        Ok(StreamChunk::Stop {
            finish_reason: Some("stop".into()),
        }),
    ])
    .await;
    assert!(result.ttft_ms > 0, "the Text chunk still stamps ttft");
    assert!(
        result.ttft_ms >= 35,
        "the stamp must come from the Text chunk (after the first 20 ms sleep), \
         not the leading usage chunk — got {} ms",
        result.ttft_ms
    );
}
