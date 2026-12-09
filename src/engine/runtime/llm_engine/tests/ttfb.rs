//! TTFB watchdog pins — the first-byte deadline that turns a silently
//! stalled provider into a retryable error instead of a hung session
//! (session 20260910_e528c7a3: 1.5 h silent hang before the watchdog).

use super::*;
use async_trait::async_trait;
use llm_trait::{Capabilities, ChatRequest, ChatStream, LlmError, LlmProvider, ProviderInfo};

struct NeverResolves;

#[async_trait]
impl LlmProvider for NeverResolves {
    async fn stream(&self, _request: ChatRequest) -> Result<ChatStream, LlmError> {
        std::future::pending().await
    }

    async fn chat(&self, _request: ChatRequest) -> Result<llm_trait::ChatResponse, LlmError> {
        Err(LlmError::Llm("not implemented".into()))
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: "never-resolves".to_string(),
            model: "never-resolves".to_string(),
            version: None,
        }
    }
}

/// The shipped default is a 600 s first-byte deadline. The old 60 s value
/// sat inside one provider's healthy TTFT spread (session swe-mimo-6690:
/// successful calls already ran 52–56 s to first byte, the 24th was killed
/// at 60 s) — misfire cost >> late dead-link report.
#[test]
fn default_ttfb_timeout_is_600s() {
    let engine = LlmEngine::new(Arc::new(NeverResolves), EventBus::new(16));
    assert_eq!(engine.ttfb_timeout(), std::time::Duration::from_secs(600));
}

/// The override drives the live watchdog: a stalled provider is cut at the
/// configured deadline with a message naming it.
#[tokio::test]
async fn with_ttfb_timeout_drives_the_watchdog() {
    let engine = LlmEngine::new(Arc::new(NeverResolves), EventBus::new(16))
        .with_ttfb_timeout(std::time::Duration::from_secs(1));
    let token = tokio_util::sync::CancellationToken::new();
    let err = engine
        .chat_stream(&[], &[], None, None, false, &token)
        .await
        .err()
        .expect("stalled provider must time out");
    assert!(
        err.to_string().contains("no response within 1s"),
        "watchdog must fire at the configured 1s, got: {err}"
    );
}
