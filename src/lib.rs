pub mod engine;
pub mod image_ops;
pub mod llm;
pub mod tool;
pub mod types;

// Re-export llm_trait for downstream use.
pub use llm_trait;

// ---------------------------------------------------------------------------
// Prelude — most commonly used types for `use agent_base::prelude::*`
// ---------------------------------------------------------------------------
pub mod prelude {
    pub use crate::engine::{
        AgentBuilder, AgentRuntime, AgentSession, AllowAllApprovalHandler, DenyAllApprovalHandler,
    };
    pub use crate::llm::ChatRequest;
    pub use crate::llm::LlmProvider as LlmProviderTrait;
    pub use crate::llm::{ChatResponse, ChatStream};
    pub use crate::tool::{
        AutoContinueTool, Content, DenyAllToolPolicy, ExecClock, ExecPauseGuard, PurposePolicy,
        PurposeVerdict, Tool, ToolContext, ToolDecision, ToolMetadata, ToolPolicy, ToolRegistry,
        TypedTool,
    };
    pub use crate::types::{
        AgentConfig, AgentError, AgentResult, ChatMessage, FinishReason, Language, Message,
        MessageRole, RunOutcome, RuntimeEvent, SessionId, TurnContext, UserEvent,
    };
}

// ---------------------------------------------------------------------------
// Agent Runtime
// ---------------------------------------------------------------------------
pub use engine::{
    AgentBuilder, AgentRuntime, AgentSession, DefaultPipeline, InMemorySessionStore, QueueMode,
    SessionId, SessionStore, SteerMessage, ToolExecutionPipeline,
};

// ---------------------------------------------------------------------------
// LLM Provider (llm-trait re-exports)
// ---------------------------------------------------------------------------
pub use llm::{ReasoningConfig, ReasoningEffort, StreamChunk, UsageInfo};

// ---------------------------------------------------------------------------
// Approval
// ---------------------------------------------------------------------------
pub use engine::{
    AllowAllApprovalHandler, ApprovalDecision, ApprovalHandler, ApprovalRequest, CompactionKind,
    CompactionOutcome, ConsecutiveFailureRecovery, ContextCompaction, ContextWindowManager,
    DenyAllApprovalHandler, GuardChain, GuardCtx, GuardDecision, GuardEffect, InvalidArgsAction,
    InvalidArgsCtx, InvalidArgsHandler, Middleware, NoopGuard, NoticeHandle, PostLlmCtx, PreLlmCtx,
    ProviderHandle, ReactLoopGuard, ReissueMissingFields, RetryOnError, RiskLevel, StopOnError,
    StreamIntegrity, ToolEnforcementConfig, ToolEnforcementMiddleware, ToolErrorAction,
    ToolErrorRecovery, TurnFactMiddleware, TurnToolLimitMiddleware, UserMessageCtx,
    estimate_messages_tokens, first_system_prompt,
};

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------
pub use tool::{
    ActivateTool, ActivationContext, AutoContinueTool, Content, DeferredTool, DenyAllToolPolicy,
    ExecClock, ExecPauseGuard, PolicyChain, PurposePolicy, PurposeVerdict, Tool, ToolActivation,
    ToolContext, ToolDecision, ToolExposure, ToolMetadata, ToolPolicy, ToolRegistry, ToolSearch,
    TypedTool, UpdatePlanTool, normalize_step_text,
};

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------
/// Text-channel leak sanitizers (see `text_toolcall`): persistence and
/// display layers scrub the model's unparsed call markup with these so the
/// shape never reaches the model's context or the transcript.
pub use engine::runtime::react::text_toolcall::{is_pure_markup, strip_call_markup};
pub use types::{RuntimeEvent, UserEvent};

// ---------------------------------------------------------------------------
// ActionExecutor seam (M3) — kernel vocabulary for action backends
// ---------------------------------------------------------------------------
pub use engine::{
    ActionBackend, ActionExecutor, DEFAULT_INTERACT_TIMEOUT, ExecCtx, ExecError,
    INTERRUPTED_SUMMARY, InteractionChannel, InteractionError, LlmTurnResult, ParseError,
    ParseOutcome, SessionError, SessionHandle,
};
pub use types::{
    Action, ActionFormat, ActionOutcome, AskAnswer, AskOption, BatchStatus, Observation,
    ObservationEvent,
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
pub use types::{AgentError, AgentResult, ErrorKind};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------
pub use types::{
    AgentConfig, ChatMessage, CheckpointData, CheckpointStep, FinishReason, ImageAttachment,
    ImageDetail, Language, Message, MessageRole, PlanItem, PlanStepStatus, ResponseFormat,
    RetryConfig, RunOutcome, RunState, SafetyConfig, SessionConfig, SessionIdGenerator,
    ToolCallMessage, ToolResultData, TurnContext, UpdatePlanArgs, shared_session_ids,
};
