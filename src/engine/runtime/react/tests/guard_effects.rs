//! Guard effect primitives exercised through the real runtime: `Effects([...])`
//! ordering, `Pass`, `Stop`, and the `on_tool_call` effects normalization.

use super::*;
use crate::engine::react_loop_guard::{GuardCtx, GuardDecision, GuardEffect, ReactLoopGuard};
use crate::types::NoticeKind;

struct OneShotEffectsGuard {
    decision: GuardDecision,
    calls: AtomicUsize,
}

impl OneShotEffectsGuard {
    fn new(decision: GuardDecision) -> Self {
        Self {
            decision,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl ReactLoopGuard for OneShotEffectsGuard {
    async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.decision.clone()
        } else {
            GuardDecision::Complete
        }
    }
}

fn text_round(text: &str) -> Vec<StreamChunk> {
    vec![
        StreamChunk::Text(text.to_string()),
        StreamChunk::Stop {
            finish_reason: Some("stop".to_string()),
        },
    ]
}

#[tokio::test]
async fn effects_notice_and_nudge_send_notice_inject_message_and_continue() {
    use crate::types::UserEvent;

    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Effects(vec![
        GuardEffect::Notice {
            kind: NoticeKind::Warning,
            text: "guard effect notice".to_string(),
        },
        GuardEffect::Nudge("keep going".to_string()),
    ])));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        text_round("one"),
        text_round("two"),
    ])))
    .system_prompt("test")
    .guard_dyn(guard)
    .build()
    .expect("build");

    let sid = runtime.create_session().await;
    let (events, outcome) = runtime
        .run_turn_collect(sid.clone(), "start")
        .await
        .expect("run ok");

    assert!(matches!(outcome, RunOutcome::Completed));
    assert!(
        events.iter().any(|e| matches!(
            e,
            RuntimeEvent::UserEvent {
                event: UserEvent::Notice { kind, source, text },
                ..
            } if *kind == NoticeKind::Warning && source == "guard" && text == "guard effect notice"
        )),
        "Effects([Notice, ...]) must deliver the notice: {events:?}"
    );
    let session = runtime.session(&sid).await.expect("session");
    assert!(
        session
            .chat_messages()
            .iter()
            .any(|m| matches!(m, ChatMessage::User { content, .. } if content == "keep going")),
        "Nudge effect must inject a user message"
    );
}

#[tokio::test]
async fn effects_nudge_then_stop_injects_then_ends_stopped() {
    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Effects(vec![
        GuardEffect::Nudge("before stop".to_string()),
        GuardEffect::Stop {
            reason: "stopped by guard".to_string(),
        },
    ])));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![text_round("one")])))
        .system_prompt("test")
        .guard_dyn(guard)
        .build()
        .expect("build");
    let captured: Arc<Mutex<Vec<TurnContext>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = captured.clone();
    runtime.on_turn_end(move |ctx| {
        captured_clone.lock().unwrap().push(ctx.clone());
    });

    let sid = runtime.create_session().await;
    let outcome = runtime
        .run_turn(sid.clone(), "start", |_| Ok(()))
        .await
        .expect("run ok");

    assert_eq!(
        outcome,
        RunOutcome::Stopped {
            reason: "stopped by guard".to_string()
        }
    );
    let session = runtime.session(&sid).await.expect("session");
    assert!(
        session
            .chat_messages()
            .iter()
            .any(|m| matches!(m, ChatMessage::User { content, .. } if content == "before stop")),
        "Nudge before Stop must have been applied"
    );
    let contexts = captured.lock().unwrap();
    assert_eq!(contexts.len(), 1, "one turn → one turn-end callback");
    assert_eq!(
        contexts[0].outcome,
        RunOutcome::Stopped {
            reason: "stopped by guard".to_string()
        }
    );
    assert_eq!(
        contexts[0].error_message, None,
        "Stop is not an error (no guard_fail payload)"
    );
}

#[tokio::test]
async fn effects_stop_ignores_following_effects() {
    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Effects(vec![
        GuardEffect::Stop {
            reason: "halt".to_string(),
        },
        GuardEffect::Nudge("ignored".to_string()),
    ])));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![text_round("one")])))
        .system_prompt("test")
        .guard_dyn(guard)
        .build()
        .expect("build");
    let sid = runtime.create_session().await;
    let outcome = runtime
        .run_turn(sid.clone(), "start", |_| Ok(()))
        .await
        .expect("run ok");
    assert_eq!(
        outcome,
        RunOutcome::Stopped {
            reason: "halt".to_string()
        }
    );
    let session = runtime.session(&sid).await.expect("session");
    assert!(
        !session
            .chat_messages()
            .iter()
            .any(|m| matches!(m, ChatMessage::User { content, .. } if content == "ignored")),
        "effects after Stop must not run"
    );
}

#[tokio::test]
async fn empty_effects_behave_like_continue() {
    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Effects(vec![])));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        text_round("one"),
        text_round("two"),
    ])))
    .system_prompt("test")
    .guard_dyn(guard)
    .build()
    .expect("build");
    let captured: Arc<Mutex<Vec<TurnContext>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = captured.clone();
    runtime.on_turn_end(move |ctx| {
        captured_clone.lock().unwrap().push(ctx.clone());
    });
    let sid = runtime.create_session().await;
    let outcome = runtime
        .run_turn(sid.clone(), "start", |_| Ok(()))
        .await
        .expect("run ok");
    assert!(matches!(outcome, RunOutcome::Completed));
    let contexts = captured.lock().unwrap();
    assert_eq!(contexts.len(), 2, "empty effects continue the loop");
    assert_eq!(contexts[0].outcome, RunOutcome::Continuing);
}

#[tokio::test]
async fn pass_behaves_like_complete_standalone() {
    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Pass));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![text_round("one")])))
        .system_prompt("test")
        .guard_dyn(guard)
        .build()
        .expect("build");
    let captured: Arc<Mutex<Vec<TurnContext>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = captured.clone();
    runtime.on_turn_end(move |ctx| {
        captured_clone.lock().unwrap().push(ctx.clone());
    });
    let sid = runtime.create_session().await;
    let outcome = runtime
        .run_turn(sid.clone(), "start", |_| Ok(()))
        .await
        .expect("run ok");
    assert!(matches!(outcome, RunOutcome::Completed));
    let contexts = captured.lock().unwrap();
    assert_eq!(contexts.len(), 1);
    assert_eq!(contexts[0].outcome, RunOutcome::Completed);
}

/// `on_tool_call` returning `Effects([RetryTurn])` must take the
/// turn-as-transaction path exactly like the legacy `RetryTurn` variant.
struct EffectsRetryGuard {
    calls: AtomicUsize,
}

#[async_trait]
impl ReactLoopGuard for EffectsRetryGuard {
    async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
        GuardDecision::Pass
    }

    async fn on_tool_call(&self, _ctx: &GuardCtx) -> GuardDecision {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            GuardDecision::Effects(vec![GuardEffect::RetryTurn])
        } else {
            GuardDecision::Pass
        }
    }
}

#[tokio::test]
async fn effects_retry_turn_on_tool_call_is_honored() {
    let guard = Arc::new(EffectsRetryGuard {
        calls: AtomicUsize::new(0),
    });
    let tool_round = vec![
        StreamChunk::ToolCall(serde_json::json!({
            "delta": {
                "tool_calls": [{
                    "id": "call_1",
                    "function": {
                        "name": "echo",
                        "arguments": "{\"text\":\"hello\"}"
                    }
                }]
            }
        })),
        StreamChunk::Stop {
            finish_reason: Some("tool_calls".to_string()),
        },
    ];
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        tool_round,
        text_round("done"),
    ])))
    .system_prompt("test")
    .register_tool(EchoTool)
    .guard_dyn(guard)
    .build()
    .expect("build");

    let sid = runtime.create_session().await;
    let (events, outcome) = runtime
        .run_turn_collect(sid.clone(), "echo hello")
        .await
        .expect("run ok");
    assert!(matches!(outcome, RunOutcome::Completed));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, RuntimeEvent::IntegrityDiscard { .. })),
        "Effects([RetryTurn]) from on_tool_call must discard and re-ask: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, RuntimeEvent::ActionStarted { .. })),
        "the discarded tool batch must never execute"
    );
}

#[tokio::test]
async fn guard_authored_messages_land_as_synthetic() {
    // Classification (2026-12-25): a guard's texts are engine-composed, never
    // the user's own words — they must ride the synthetic marker so "what did
    // the user actually say" consumers stay honest.
    let guard = Arc::new(OneShotEffectsGuard::new(GuardDecision::Effects(vec![
        GuardEffect::Nudge("keep going".to_string()),
        GuardEffect::DisableThinking {
            nudge: "thinking off notice".to_string(),
        },
    ])));
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        text_round("one"),
        text_round("two"),
    ])))
    .system_prompt("test")
    .guard_dyn(guard)
    .build()
    .expect("build");

    let sid = runtime.create_session().await;
    runtime
        .run_turn(sid.clone(), "start", |_| Ok(()))
        .await
        .expect("run ok");

    let session = runtime.session(&sid).await.expect("session");
    for needle in ["keep going", "thinking off notice"] {
        let landed: Vec<&ChatMessage> = session
            .chat_messages()
            .iter()
            .filter(|m| matches!(m, ChatMessage::User { content, .. } if content == needle))
            .collect();
        assert_eq!(
            landed.len(),
            1,
            "{needle} should land once: {:?}",
            session.chat_messages()
        );
        assert!(
            landed[0].is_synthetic(),
            "guard message {needle:?} must carry the synthetic marker"
        );
    }
}
