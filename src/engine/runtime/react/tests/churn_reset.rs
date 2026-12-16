//! Churn window vs. history replacement (空转 v1).
//!
//! The churn window records which result hashes the model has already seen. A
//! `CompactionKind::Reset` installs a message list the model has NOT seen —
//! rotated history even carries residue lines that tell the model to re-read
//! (`[an image attached earlier — call view_image(path) to re-inspect]`). That
//! re-read is progress; judging it against hashes from the replaced window
//! reports the family's own advice as churn.
//!
//! Session 20261215_3d9aeaf5 is the live anatomy: after a window rotation the
//! agent called `view_image` on the same path twice, each call returned the same
//! metadata line, and the second was flagged `churn: view_image spun 2×` —
//! while the actual fault was the proxy dropping the picture (every call brought
//! the same nothing). The false positive is the one this test closes.

use super::*;
use crate::engine::{CompactionKind, CompactionOutcome, ContextCompaction};
use crate::types::{NoticeKind, SessionId, UserEvent};

/// Compactor that fires one `Reset` on its first call, then stays quiet.
/// The replacement is the messages it was handed — a valid no-reorder
/// sequence; only the kind matters to the window.
struct OneResetCompactor {
    fired: Mutex<bool>,
}

impl OneResetCompactor {
    fn new() -> Self {
        Self {
            fired: Mutex::new(false),
        }
    }
}

#[async_trait]
impl ContextCompaction for OneResetCompactor {
    async fn compact(
        &self,
        _session_id: &SessionId,
        messages: &[ChatMessage],
    ) -> Option<CompactionOutcome> {
        let mut fired = self.fired.lock().unwrap();
        if *fired {
            return None;
        }
        *fired = true;
        Some(CompactionOutcome {
            kind: CompactionKind::Reset,
            messages: messages.to_vec(),
        })
    }

    fn token_count_hint(&self, _session_id: &SessionId) -> Option<usize> {
        None
    }
}

fn echo_round(id: &str, text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::ToolCall(serde_json::json!({
            "delta": { "tool_calls": [{
                "id": id,
                "index": 0,
                "function": { "name": "echo", "arguments": format!("{{\"text\":\"{text}\"}}") }
            }]}
        })),
        StreamChunk::Stop {
            finish_reason: Some("tool_use".to_string()),
        },
    ]
}

fn done_round() -> Vec<StreamChunk> {
    vec![
        StreamChunk::Text("done".to_string()),
        StreamChunk::Stop {
            finish_reason: Some("stop".to_string()),
        },
    ]
}

async fn run_and_collect_churn(compactor: Option<Arc<dyn ContextCompaction>>) -> u32 {
    let runtime = {
        let builder = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
            echo_round("c1", "same"),
            echo_round("c2", "same"),
            done_round(),
        ])))
        .system_prompt("test")
        .register_tool(EchoTool);
        match compactor {
            Some(c) => builder.context_compactor(c),
            None => builder,
        }
        .build()
        .expect("build runtime")
    };

    let sid = runtime.create_session().await;
    let notices = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = notices.clone();
    runtime
        .run_turn(sid.clone(), "echo twice", move |event| {
            if let RuntimeEvent::UserEvent {
                event: UserEvent::Notice { kind, source, text },
                ..
            } = event
                && kind == NoticeKind::Attention
                && source.contains("churn")
            {
                sink.lock().unwrap().push(text);
            }
            Ok(())
        })
        .await
        .expect("run_turn completes");

    assert!(
        notices.lock().unwrap().is_empty(),
        "no churn expected after a window reset: {:?}",
        notices.lock().unwrap()
    );

    let session = runtime.session(&sid).await.expect("session exists");
    session.run_state.churn_count
}

/// controls: the same call with the same result is a spin episode when NO
/// history replacement happened — the positive probe that the detector still
/// works, so the reset test below is not passing on a dead detector.
#[tokio::test]
async fn a_stale_repeat_without_a_reset_is_still_churn() {
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        echo_round("c1", "same"),
        echo_round("c2", "same"),
        done_round(),
    ])))
    .system_prompt("test")
    .register_tool(EchoTool)
    .build()
    .expect("build runtime");

    let sid = runtime.create_session().await;
    let notices = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = notices.clone();
    runtime
        .run_turn(sid.clone(), "echo twice", move |event| {
            if let RuntimeEvent::UserEvent {
                event: UserEvent::Notice { source, text, .. },
                ..
            } = event
                && source.contains("churn")
            {
                sink.lock().unwrap().push(text);
            }
            Ok(())
        })
        .await
        .expect("run_turn completes");

    assert_eq!(
        notices.lock().unwrap().len(),
        1,
        "the second identical stale repeat is an episode: {:?}",
        notices.lock().unwrap()
    );
}

/// protects: a window reset re-arms the churn window — the first repeat of a
/// hash the model saw only in the replaced history is progress, not churn.
/// fails_when=the episode fires after the reset (rotation advice judged as a
/// spin), or the count is bumped by it.
#[tokio::test]
async fn a_window_reset_re_arms_the_churn_window() {
    let churn = run_and_collect_churn(Some(Arc::new(OneResetCompactor::new()))).await;
    assert_eq!(churn, 0, "a reset window judges the repeat as first-seen");
}
