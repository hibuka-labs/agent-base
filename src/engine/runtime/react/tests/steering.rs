use super::*;

/// Scripted LLM that records the message list of every request, so tests can
/// assert exactly what the model saw — the regression surface of session
/// 20261207_3039458e ("贴了图但是 ai 说没有看到图") is request content.
struct RecordingSteerProvider {
    script: Mutex<std::vec::IntoIter<Vec<StreamChunk>>>,
    requests: Mutex<Vec<Vec<ChatMessage>>>,
}

impl RecordingSteerProvider {
    fn new(script: Vec<Vec<StreamChunk>>) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(script.into_iter()),
            requests: Mutex::new(Vec::new()),
        })
    }

    /// All User messages the model saw, in request order (flattened).
    fn user_messages_seen(&self) -> Vec<ChatMessage> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .flat_map(|msgs| {
                msgs.iter().filter_map(|m| match m {
                    ChatMessage::User { .. } => Some(m.clone()),
                    _ => None,
                })
            })
            .collect()
    }
}

#[async_trait]
impl LlmProvider for RecordingSteerProvider {
    async fn stream(
        &self,
        request: llm_trait::ChatRequest,
    ) -> Result<llm_trait::ChatStream, llm_trait::LlmError> {
        self.requests.lock().unwrap().push(request.messages.clone());
        let chunks: Vec<Result<StreamChunk, llm_trait::LlmError>> = self
            .script
            .lock()
            .unwrap()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(Ok)
            .collect();
        Ok(llm_trait::ChatStream::new(Box::pin(
            futures_util::stream::iter(chunks),
        )))
    }

    async fn chat(
        &self,
        _request: llm_trait::ChatRequest,
    ) -> Result<llm_trait::ChatResponse, llm_trait::LlmError> {
        Ok(llm_trait::ChatResponse {
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![],
            usage: Default::default(),
            finish_reason: llm_trait::response::FinishReason::Stop,
            raw: None,
            thinking_signature: None,
        })
    }

    fn capabilities(&self) -> llm_trait::Capabilities {
        llm_trait::Capabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_thinking: false,
            max_context_tokens: None,
            max_output_tokens: None,
        }
    }

    fn info(&self) -> llm_trait::ProviderInfo {
        llm_trait::ProviderInfo {
            name: "test".to_string(),
            model: "test".to_string(),
            version: None,
        }
    }
}

fn png() -> crate::types::ImageAttachment {
    crate::types::ImageAttachment::Base64 {
        data: "aGVsbG8=".to_string(),
        media_type: Some("image/png".to_string()),
        detail: None,
    }
}

fn plain_text_response() -> Vec<StreamChunk> {
    vec![
        StreamChunk::Text("done".to_string()),
        StreamChunk::Stop {
            finish_reason: Some("stop".to_string()),
        },
    ]
}

/// protects: a screenshot queued mid-run reaches the model with the steer
/// text. Session 20261207_3039458e — the user pasted three screenshots into a
/// running turn and the model answered it could not see any image: the
/// injection pushed the text alone. fails_when: the steered User message the
/// model sees carries no image attachment. no_claim: pixel content.
#[tokio::test]
async fn steer_with_images_reaches_the_model_as_an_image_message() {
    let provider = RecordingSteerProvider::new(vec![plain_text_response()]);
    let runtime = AgentBuilder::new(provider.clone())
        .system_prompt("test")
        .build()
        .expect("build runtime");
    let sid = runtime.create_session().await;

    runtime.steer_with_images("看看这张图".to_string(), vec![png()]);
    let result = runtime
        .run_turn(sid.clone(), "这个问题怎么解", |_| Ok(()))
        .await;
    assert!(result.is_ok(), "turn should complete: {:?}", result.err());

    let seen = provider.user_messages_seen();
    let steer = seen
        .iter()
        .find(|m| matches!(m, ChatMessage::User { content, .. } if content.contains("看看这张图")))
        .expect("the steered message must reach the model at all");
    let ChatMessage::User { images, .. } = steer else {
        unreachable!("matched a User message");
    };
    assert_eq!(
        images.len(),
        1,
        "the screenshot must ride the steered message into the request"
    );
}

/// protects: the text-only face stays text-only — a plain `steer` never
/// fabricates attachments. fails_when: a plain steer arrives with images.
#[tokio::test]
async fn plain_steer_stays_text_only() {
    let provider = RecordingSteerProvider::new(vec![plain_text_response()]);
    let runtime = AgentBuilder::new(provider.clone())
        .system_prompt("test")
        .build()
        .expect("build runtime");
    let sid = runtime.create_session().await;

    runtime.steer("继续".to_string());
    let result = runtime.run_turn(sid.clone(), "问题", |_| Ok(())).await;
    assert!(result.is_ok());

    let seen = provider.user_messages_seen();
    let steer = seen
        .iter()
        .find(|m| matches!(m, ChatMessage::User { content, .. } if content.contains("继续")))
        .expect("the steered message must reach the model");
    let ChatMessage::User { images, .. } = steer else {
        unreachable!("matched a User message");
    };
    assert!(images.is_empty(), "a plain steer carries no pictures");
}
