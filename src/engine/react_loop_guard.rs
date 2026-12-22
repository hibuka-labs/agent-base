use std::sync::Arc;

use async_trait::async_trait;

// Re-export from agent-types (single source of truth).
pub use agent_types::{
    GuardCtx, GuardDecision, GuardEffect, GuardToolCall, HistoryOp, StreamIntegrity,
};

use crate::engine::runtime::{NoticeHandle, ProviderHandle};

/// React Loop Guard trait — single unified entry point.
///
/// Runtime builds GuardCtx (with scene hints), guard decides what to do.
/// The guard has full control: it can trust the hints or re-detect.
#[async_trait]
pub trait ReactLoopGuard: Send + Sync {
    /// Unified entry point — guard judges the scene and returns a decision.
    async fn on_turn(&self, ctx: &GuardCtx) -> GuardDecision;

    /// Callback when model calls a tool (new)
    ///
    /// Default implementation: returns Pass (no opinion — let the rest of
    /// the chain / runtime logic continue).
    ///
    /// Usage:
    /// - DefaultGuard can return RestoreThinking here
    /// - Other guards can record tool call history
    ///
    /// Note: This callback is called before tool execution, Guard cannot prevent tool execution
    async fn on_tool_call(&self, _ctx: &GuardCtx) -> GuardDecision {
        GuardDecision::Pass
    }

    /// Receive the engine's notice handle (Batch E). Called once by the
    /// runtime when the guard is registered, before any run starts. Guards
    /// that want to surface display-only notices (e.g. judge degradation)
    /// store the handle; the default implementation ignores it, so existing
    /// implementers are unaffected.
    fn set_notice(&self, _handle: NoticeHandle) {}

    /// Receive the engine's live provider handle. Called once by the runtime
    /// when the guard is registered (next to [`Self::set_notice`]). A guard
    /// that runs LLM calls of its own (e.g. a completion judge) MUST resolve
    /// its client through this handle instead of holding the provider clone
    /// it was built with: a `/model` swap replaces the engine's provider, and
    /// a build-time clone keeps answering as the old model (session
    /// 20261107_27dc727a). Default: ignore, so existing implementers are
    /// unaffected.
    fn set_provider_source(&self, _handle: ProviderHandle) {}
}

/// One registered guard in a [`GuardChain`].
struct GuardEntry {
    priority: i32,
    order: usize,
    guard: Arc<dyn ReactLoopGuard>,
}

/// Composes multiple guards into one: priority descending (larger runs first),
/// registration order breaking ties. `on_turn` / `on_tool_call` ask guards in
/// order; the first non-`Pass` decision wins (short-circuit); all `Pass`
/// yields `Complete`. `set_notice` / `set_provider_source` are broadcast to
/// every entry (an entry may still swallow the handle itself).
pub struct GuardChain {
    entries: Vec<GuardEntry>,
}

impl GuardChain {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(mut self, priority: i32, guard: Arc<dyn ReactLoopGuard>) -> Self {
        let order = self.entries.len();
        self.entries.push(GuardEntry {
            priority,
            order,
            guard,
        });
        self.entries
            .sort_by(|a, b| b.priority.cmp(&a.priority).then(a.order.cmp(&b.order)));
        self
    }
}

impl Default for GuardChain {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ReactLoopGuard for GuardChain {
    async fn on_turn(&self, ctx: &GuardCtx) -> GuardDecision {
        for entry in &self.entries {
            let decision = entry.guard.on_turn(ctx).await;
            if !matches!(decision, GuardDecision::Pass) {
                return decision;
            }
        }
        GuardDecision::Complete
    }

    async fn on_tool_call(&self, ctx: &GuardCtx) -> GuardDecision {
        for entry in &self.entries {
            let decision = entry.guard.on_tool_call(ctx).await;
            if !matches!(decision, GuardDecision::Pass) {
                return decision;
            }
        }
        GuardDecision::Complete
    }

    fn set_notice(&self, handle: NoticeHandle) {
        for entry in &self.entries {
            entry.guard.set_notice(handle.clone());
        }
    }

    fn set_provider_source(&self, handle: ProviderHandle) {
        for entry in &self.entries {
            entry.guard.set_provider_source(handle.clone());
        }
    }
}

/// Default guard — fails on degenerate states, completes on normal flow.
///
/// This is the default guard injected when no custom guard is set.
/// It provides basic safety: reasoning-only and empty responses fail,
/// text-only responses complete normally.
pub struct NoopGuard;

#[async_trait]
impl ReactLoopGuard for NoopGuard {
    async fn on_turn(&self, ctx: &GuardCtx) -> GuardDecision {
        if ctx.is_reasoning_only || ctx.is_empty_response {
            GuardDecision::Fail {
                error: if ctx.is_reasoning_only {
                    "model produced only reasoning, no output".to_string()
                } else {
                    "model returned empty response".to_string()
                },
            }
        } else {
            GuardDecision::Complete
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_types::{FinishReason, SessionId};

    #[tokio::test]
    async fn test_noop_guard_returns_complete() {
        let guard = NoopGuard;
        let ctx = GuardCtx {
            model: String::new(),
            thinking_tokens: 0,
            turn_tool_calls: vec![],
            run_actions: vec![],
            session_id: SessionId {
                id: 1,
                external_id: None,
            },
            turn_count: 1,
            user_input: "test".to_string(),
            model_response: "response".to_string(),
            finish_reason: FinishReason::Stop,
            available_tools: vec![],
            reasoning_only_strikes: 0,
            total_reasoning_only_turns: 0,
            empty_response_strikes: 0,
            run_has_actions: false,
            last_tool_calls_invalid: false,
            all_user_inputs: vec!["test".to_string()],
            is_reasoning_only: false,
            is_empty_response: false,
            is_text_only: false,
            awaiting_human: false,
            thinking_disabled: false,
            original_thinking_enabled: true,
            remaining_turns: 50,
            integrity: Default::default(),
            has_visible_text: false,
            has_thinking: false,
            silent_retries_in_round: 0,
        };

        assert!(matches!(guard.on_turn(&ctx).await, GuardDecision::Complete));
    }

    #[tokio::test]
    async fn test_noop_guard_handles_degenerate_states() {
        let guard = NoopGuard;

        // reasoning-only → Fail
        let ctx = GuardCtx {
            model: String::new(),
            thinking_tokens: 0,
            turn_tool_calls: vec![],
            session_id: SessionId::new(1),
            turn_count: 1,
            user_input: "test".to_string(),
            model_response: "".to_string(),
            finish_reason: FinishReason::Stop,
            available_tools: vec![],
            reasoning_only_strikes: 1,
            total_reasoning_only_turns: 1,
            empty_response_strikes: 0,
            run_has_actions: false,
            run_actions: vec![],
            last_tool_calls_invalid: false,
            all_user_inputs: vec!["test".to_string()],
            is_reasoning_only: true,
            is_empty_response: false,
            is_text_only: false,
            awaiting_human: false,
            thinking_disabled: false,
            original_thinking_enabled: true,
            remaining_turns: 50,
            integrity: Default::default(),
            has_visible_text: false,
            has_thinking: false,
            silent_retries_in_round: 0,
        };
        assert!(matches!(
            guard.on_turn(&ctx).await,
            GuardDecision::Fail { .. }
        ));

        // empty response → Fail
        let mut ctx2 = ctx.clone();
        ctx2.is_reasoning_only = false;
        ctx2.is_empty_response = true;
        assert!(matches!(
            guard.on_turn(&ctx2).await,
            GuardDecision::Fail { .. }
        ));

        // text-only → Complete
        let mut ctx3 = ctx.clone();
        ctx3.is_reasoning_only = false;
        ctx3.is_empty_response = false;
        ctx3.is_text_only = true;
        assert!(matches!(
            guard.on_turn(&ctx3).await,
            GuardDecision::Complete
        ));

        // no flags → Complete
        let mut ctx4 = ctx.clone();
        ctx4.is_reasoning_only = false;
        ctx4.is_text_only = false;
        assert!(matches!(
            guard.on_turn(&ctx4).await,
            GuardDecision::Complete
        ));
    }

    // ── GuardChain ──────────────────────────────────────────────────────

    struct StubProvider;

    #[async_trait]
    impl llm_trait::LlmProvider for StubProvider {
        async fn stream(
            &self,
            _request: llm_trait::ChatRequest,
        ) -> Result<llm_trait::ChatStream, llm_trait::LlmError> {
            Err(llm_trait::LlmError::llm("stub"))
        }

        async fn chat(
            &self,
            _request: llm_trait::ChatRequest,
        ) -> Result<llm_trait::ChatResponse, llm_trait::LlmError> {
            Err(llm_trait::LlmError::llm("stub"))
        }

        fn capabilities(&self) -> llm_trait::Capabilities {
            Default::default()
        }

        fn info(&self) -> llm_trait::ProviderInfo {
            llm_trait::ProviderInfo {
                name: "stub".to_string(),
                model: "stub".to_string(),
                version: None,
            }
        }
    }

    fn chain_ctx() -> GuardCtx {
        GuardCtx {
            model: String::new(),
            thinking_tokens: 0,
            turn_tool_calls: vec![],
            run_actions: vec![],
            session_id: SessionId::new(1),
            turn_count: 1,
            user_input: "test".to_string(),
            model_response: "response".to_string(),
            finish_reason: FinishReason::Stop,
            available_tools: vec![],
            reasoning_only_strikes: 0,
            total_reasoning_only_turns: 0,
            empty_response_strikes: 0,
            run_has_actions: false,
            last_tool_calls_invalid: false,
            all_user_inputs: vec!["test".to_string()],
            is_reasoning_only: false,
            is_empty_response: false,
            is_text_only: false,
            awaiting_human: false,
            thinking_disabled: false,
            original_thinking_enabled: true,
            remaining_turns: 50,
            integrity: Default::default(),
            has_visible_text: false,
            has_thinking: false,
            silent_retries_in_round: 0,
        }
    }

    struct ChainGuard {
        name: &'static str,
        log: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
        turn: GuardDecision,
        tool: GuardDecision,
        notice: std::sync::Mutex<Option<NoticeHandle>>,
        provider_source: std::sync::atomic::AtomicBool,
    }

    impl ChainGuard {
        fn new(
            name: &'static str,
            log: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
            turn: GuardDecision,
            tool: GuardDecision,
        ) -> Self {
            Self {
                name,
                log,
                turn,
                tool,
                notice: std::sync::Mutex::new(None),
                provider_source: std::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    #[async_trait]
    impl ReactLoopGuard for ChainGuard {
        async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
            self.log.lock().unwrap().push(self.name);
            self.turn.clone()
        }

        async fn on_tool_call(&self, _ctx: &GuardCtx) -> GuardDecision {
            self.log.lock().unwrap().push(self.name);
            self.tool.clone()
        }

        fn set_notice(&self, handle: NoticeHandle) {
            *self.notice.lock().unwrap() = Some(handle);
        }

        fn set_provider_source(&self, _handle: ProviderHandle) {
            self.provider_source
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn guard_chain_short_circuits_on_first_non_pass_by_priority() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let high = std::sync::Arc::new(ChainGuard::new(
            "high",
            log.clone(),
            GuardDecision::Pass,
            GuardDecision::Pass,
        ));
        let mid = std::sync::Arc::new(ChainGuard::new(
            "mid",
            log.clone(),
            GuardDecision::Continue {
                nudge: Some("mid".to_string()),
            },
            GuardDecision::RetryTurn,
        ));
        let low = std::sync::Arc::new(ChainGuard::new(
            "low",
            log.clone(),
            GuardDecision::Complete,
            GuardDecision::Complete,
        ));
        let chain = GuardChain::new().push(0, low).push(20, high).push(10, mid);
        let ctx = chain_ctx();

        let decision = chain.on_turn(&ctx).await;
        assert!(matches!(
            decision,
            GuardDecision::Continue { nudge: Some(n) } if n == "mid"
        ));
        assert_eq!(*log.lock().unwrap(), vec!["high", "mid"]);

        log.lock().unwrap().clear();
        let decision = chain.on_tool_call(&ctx).await;
        assert!(matches!(decision, GuardDecision::RetryTurn));
        assert_eq!(*log.lock().unwrap(), vec!["high", "mid"]);
    }

    #[tokio::test]
    async fn guard_chain_all_pass_yields_complete() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let chain = GuardChain::new()
            .push(
                20,
                std::sync::Arc::new(ChainGuard::new(
                    "a",
                    log.clone(),
                    GuardDecision::Pass,
                    GuardDecision::Pass,
                )),
            )
            .push(
                10,
                std::sync::Arc::new(ChainGuard::new(
                    "b",
                    log.clone(),
                    GuardDecision::Pass,
                    GuardDecision::Pass,
                )),
            );
        let ctx = chain_ctx();
        assert!(matches!(chain.on_turn(&ctx).await, GuardDecision::Complete));
        assert!(matches!(
            chain.on_tool_call(&ctx).await,
            GuardDecision::Complete
        ));
        assert_eq!(*log.lock().unwrap(), vec!["a", "b", "a", "b"]);
    }

    #[test]
    fn guard_chain_broadcasts_notice_and_provider_source_to_every_entry() {
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let a = std::sync::Arc::new(ChainGuard::new(
            "a",
            log.clone(),
            GuardDecision::Pass,
            GuardDecision::Pass,
        ));
        let b = std::sync::Arc::new(ChainGuard::new(
            "b",
            log,
            GuardDecision::Pass,
            GuardDecision::Pass,
        ));
        let chain = GuardChain::new().push(20, a.clone()).push(10, b.clone());

        let (handle, _rx) = NoticeHandle::new_channel();
        chain.set_notice(handle);
        assert!(a.notice.lock().unwrap().is_some());
        assert!(b.notice.lock().unwrap().is_some());

        chain.set_provider_source(ProviderHandle::new(std::sync::Arc::new(StubProvider)));
        assert!(a.provider_source.load(std::sync::atomic::Ordering::SeqCst));
        assert!(b.provider_source.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn trait_default_on_tool_call_is_pass() {
        struct TurnOnlyGuard;
        #[async_trait]
        impl ReactLoopGuard for TurnOnlyGuard {
            async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
                GuardDecision::Complete
            }
        }
        let ctx = chain_ctx();
        assert!(matches!(
            TurnOnlyGuard.on_tool_call(&ctx).await,
            GuardDecision::Pass
        ));
    }
}
