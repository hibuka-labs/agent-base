use std::sync::{Arc, Mutex, RwLock as StdRwLock};
use std::time::Duration;
use tokio::sync::{RwLock, mpsc};
use tokio_util::sync::CancellationToken;

use crate::engine::context::{ContextCompaction, ContextWindowManager};
use crate::engine::executor::{ActionBackend, ExecCtx, InteractionChannel};
use crate::engine::middleware::MiddlewareRef;
use crate::engine::react_loop_guard::{NoopGuard, ReactLoopGuard};
use crate::engine::runtime::event_bus::EventBus;
use crate::engine::runtime::llm_engine::LlmEngine;
use crate::engine::runtime::message_queue::MessageQueue;
use crate::engine::runtime::session_manager::SessionManager;
use crate::engine::runtime::tool_engine::ToolEngine;
use crate::types::ConvertToLlmFn;
use crate::types::{ActionFormat, AgentConfig, AgentError, AgentResult, SessionId, TurnContext};

/// Turn-end callback type: receives TurnContext, no return value.
pub type TurnEndCallback = Arc<dyn Fn(&TurnContext) + Send + Sync>;

pub(crate) struct RuntimeCore {
    pub(crate) config: Arc<RwLock<AgentConfig>>,
    pub(crate) llm_engine: LlmEngine,
    pub(crate) tool_engine: ToolEngine,
    pub(crate) session_manager: SessionManager,
    pub(crate) event_bus: EventBus,
    pub(crate) context_manager: Option<ContextWindowManager>,
    pub(crate) middlewares: Vec<MiddlewareRef>,
    pub(crate) cancel_token: Mutex<CancellationToken>,
    /// Turn-end callbacks registered by consumers.
    /// Uses std::sync::RwLock — registration is cold-path and read-lock is brief.
    pub(crate) turn_end_callbacks: StdRwLock<Vec<TurnEndCallback>>,
    /// Dual-queue message system (steering + follow-up).
    pub(crate) message_queue: MessageQueue,
    /// Optional callback to transform messages before sending to LLM.
    pub(crate) convert_to_llm: Option<ConvertToLlmFn>,
    /// Guard for react loop completion detection.
    pub(crate) guard: Arc<dyn ReactLoopGuard>,
    /// Optional inline context compactor (e.g., agent-works ContextCompactor).
    pub(crate) context_compactor: Option<Arc<dyn ContextCompaction>>,
    /// Engine notice channel receiver end. The pump (drain_notices) forwards
    /// pending notices into the event stream at run end; the sender side is
    /// cloned out to guards via `ReactLoopGuard::set_notice`.
    pub(crate) notice_rx: Mutex<mpsc::UnboundedReceiver<crate::types::Notice>>,
    /// Publish side of the engine notice channel, kept on the core so
    /// engine-level mechanisms it mounts (churn detection) can surface a line
    /// without threading a handle through every call site. The guard gets its
    /// own clone at construction.
    pub(crate) notice: crate::engine::runtime::NoticeHandle,
    /// Per-session churn windows (空转 v1): fed from tool batches, cleared at
    /// run entry, counted into `RunState::churn_count` — deliberately outside
    /// `RunState` so the window never rides a checkpoint.
    pub(crate) churn: crate::tool::churn::ChurnDetector,
    /// The mounted action backend (T10c): text turns route to it, envelope
    /// turns keep the built-in tool-call backend. One per runtime — build one
    /// runtime per session when the backend holds a resident engine.
    pub(crate) action_backend: Option<tokio::sync::Mutex<Box<dyn ActionBackend>>>,
    /// Product interaction surface for the action backend's `ExecCtx` (OV-6);
    /// fail-closed stand-in when the product mounts none.
    pub(crate) interact: Arc<dyn InteractionChannel>,
    /// Per-interaction deadline for the action backend's `ExecCtx` (`None` =
    /// unbounded human time — the run's cancel token is the only guard).
    pub(crate) interact_timeout: Option<Duration>,
    /// Which `Deferred` tools the model has opened this session. Seeded into
    /// every turn's [`crate::tool::ActivationContext`] so an opened tool is on
    /// the next request without asking again. Shared with the
    /// [`crate::tool::ToolSearch`] that writes to it — same `Arc`, same set.
    pub(crate) activation: crate::tool::ToolActivation,
    /// Per-session last observed wire tool-set fingerprint (prompt-cache
    /// observability): a change moves the tools array at the head of the
    /// cached prefix and is logged at INFO. Never alters the request.
    pub(crate) tool_defs_seen:
        Mutex<std::collections::HashMap<SessionId, crate::tool::fingerprint::ToolDefsSnapshot>>,
}

impl RuntimeCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: AgentConfig,
        llm_engine: LlmEngine,
        tool_engine: ToolEngine,
        session_manager: SessionManager,
        event_bus: EventBus,
        context_manager: Option<ContextWindowManager>,
        middlewares: Vec<MiddlewareRef>,
        convert_to_llm: Option<ConvertToLlmFn>,
        guard: Option<Arc<dyn ReactLoopGuard>>,
        context_compactor: Option<Arc<dyn ContextCompaction>>,
        action_backend: Option<Box<dyn ActionBackend>>,
        interact: Arc<dyn InteractionChannel>,
        interact_timeout: Option<Duration>,
        activation: crate::tool::ToolActivation,
    ) -> Self {
        // Engine notice channel (Batch E): guards get the sender via
        // set_notice; drain_notices forwards pending notices at run end. The
        // core keeps its own clone for the mechanisms it mounts (churn).
        let (notice_tx, notice_rx) = mpsc::unbounded_channel::<crate::types::Notice>();
        let notice = crate::engine::runtime::NoticeHandle::new(notice_tx);
        // The engine's live provider handle (same wiring moment as the notice
        // handle): a guard with LLM calls of its own (the completion judge)
        // resolves its client through this, so a `/model` swap reaches it
        // instead of leaving it judging on its build-time provider.
        let provider_source = llm_engine.provider_handle();
        if let Some(guard) = &guard {
            guard.set_notice(notice.clone());
            guard.set_provider_source(provider_source);
        }
        Self {
            config: Arc::new(RwLock::new(config)),
            llm_engine,
            tool_engine,
            session_manager,
            event_bus,
            context_manager,
            middlewares,
            cancel_token: Mutex::new(CancellationToken::new()),
            turn_end_callbacks: StdRwLock::new(Vec::new()),
            message_queue: MessageQueue::new(),
            convert_to_llm,
            guard: guard.unwrap_or_else(|| Arc::new(NoopGuard)),
            context_compactor,
            notice_rx: Mutex::new(notice_rx),
            notice,
            churn: crate::tool::churn::ChurnDetector::new(),
            action_backend: action_backend.map(tokio::sync::Mutex::new),
            interact,
            interact_timeout,
            activation,
            tool_defs_seen: Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// One run's execution context for a mounted action backend (T10c): the
    /// run's cancel token plus the product's interaction surface, under the
    /// configured per-interaction deadline.
    pub(crate) fn exec_ctx(&self) -> ExecCtx {
        ExecCtx::new(self.cancel_token(), Arc::clone(&self.interact))
            .with_interact_timeout(self.interact_timeout)
    }

    /// The action formats this runtime can resume (T5/T10c): the built-in
    /// tool-call backend plus the mounted one, if any.
    pub(crate) async fn resume_formats(&self) -> Vec<ActionFormat> {
        let mut formats = vec![ActionFormat::ToolCall];
        if let Some(backend) = &self.action_backend {
            formats.push(backend.lock().await.format());
        }
        formats
    }

    /// Get a clone of the current cancel token
    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel_token.lock().unwrap().clone()
    }

    /// Reset the cancel token (called before each run_turn)
    pub fn reset_cancel(&self) {
        *self.cancel_token.lock().unwrap() = CancellationToken::new();
    }

    /// Send the cancellation signal
    pub fn cancel(&self) {
        self.cancel_token.lock().unwrap().cancel();
    }

    /// Check if cancellation has been requested
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.lock().unwrap().is_cancelled()
    }

    /// Get a clone of config (async version)
    pub async fn config_snapshot_async(&self) -> AgentConfig {
        self.config.read().await.clone()
    }

    pub async fn validate_session(&self, session_id: &SessionId) -> AgentResult<()> {
        if self.session_manager.session(session_id).await.is_none() {
            return Err(AgentError::session_not_found(session_id.id));
        }
        Ok(())
    }

    pub async fn with_session_mut<F, R>(&self, session_id: &SessionId, f: F) -> AgentResult<R>
    where
        F: FnOnce(&mut crate::engine::AgentSession) -> R,
    {
        self.session_manager.with_session_mut(session_id, f).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cancel_token_initial_state() {
        // Create a simple RuntimeCore for testing
        // Note: we only test the cancel_token field behavior
        let token = CancellationToken::new();
        assert!(!token.is_cancelled());

        let token_clone = token.clone();
        assert!(!token_clone.is_cancelled());

        token.cancel();
        assert!(token.is_cancelled());
        assert!(token_clone.is_cancelled());
    }

    #[test]
    fn test_cancel_token_reset() {
        let token = CancellationToken::new();
        token.cancel();
        assert!(token.is_cancelled());

        // After reset, should be a new token
        let new_token = CancellationToken::new();
        assert!(!new_token.is_cancelled());
    }

    #[tokio::test]
    async fn test_cancel_token_select() {
        let token = CancellationToken::new();
        let token_clone = token.clone();

        // Spawn a task to cancel the token
        let handle = tokio::spawn(async move {
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
            token_clone.cancel();
        });

        // Wait for cancellation
        token.cancelled().await;
        assert!(token.is_cancelled());

        handle.await.unwrap();
    }
}
