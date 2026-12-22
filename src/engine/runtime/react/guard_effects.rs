//! Guard decision execution — one executor for the primitive effect list.
//!
//! Legacy `GuardDecision` variants map onto [`GuardEffect`] via
//! [`GuardDecision::into_effects`]; `Pass` is normalized to `Complete` here.
//! `on_tool_call` paths share the same normalization (inspect the effects
//! list, never the raw variant).

use crate::engine::react_loop_guard::{GuardDecision, GuardEffect};
use crate::engine::runtime::plan_runner::RuntimeCore;
use crate::types::{AgentResult, MessageRole, RunOutcome};

use super::turn_end::TurnEndCtx;
use super::turn_guard::{TurnCtx, TurnMetrics};
use super::turn_loop::TurnFlow;

impl RuntimeCore {
    /// Execute a guard decision — normalize `Pass` to `Complete`, map the
    /// decision onto effect primitives, and run them through the shared
    /// executor.
    pub(super) async fn execute_guard_decision(
        &self,
        decision: GuardDecision,
        turn_ctx: &TurnCtx<'_>,
        metrics: &TurnMetrics<'_>,
    ) -> AgentResult<TurnFlow> {
        let decision = match decision {
            GuardDecision::Pass => GuardDecision::Complete,
            other => other,
        };
        self.apply_guard_effects(decision.into_effects(), turn_ctx, metrics)
            .await
    }

    /// Execute primitive guard effects in order. Terminal effects
    /// (`Complete` / `Stop` / `Fail`) decide the outcome immediately and
    /// ignore the remainder of the list; non-terminal effects take effect and
    /// the list falls through to `TurnFlow::Continue`.
    pub(super) async fn apply_guard_effects(
        &self,
        effects: Vec<GuardEffect>,
        turn_ctx: &TurnCtx<'_>,
        metrics: &TurnMetrics<'_>,
    ) -> AgentResult<TurnFlow> {
        // Legacy branches fire one `Continuing` turn-end for decisions that
        // close the turn's judgement (Continue / nudge / history rewrite /
        // thinking disable / retry / display notice). `RestoreThinking` is a
        // mid-stream state flip that never fired one — keep that exact.
        let mut needs_turn_end = effects.is_empty();
        for effect in effects {
            match effect {
                GuardEffect::Continue => {
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        "guard decided to continue"
                    );
                    needs_turn_end = true;
                }
                GuardEffect::Nudge(msg) => {
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        "guard decided to continue"
                    );
                    self.with_session_mut(turn_ctx.session_id, |session| {
                        session.push_message(MessageRole::User, &msg);
                    })
                    .await?;
                    needs_turn_end = true;
                }
                GuardEffect::Complete => {
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        "guard decided task is complete"
                    );
                    self.fire_turn_end(TurnEndCtx {
                        ttft_ms: metrics.ttft_ms,
                        llm_duration_ms: metrics.llm_duration_ms,
                        usage: metrics.usage,
                        text_length: metrics.text_len,
                        has_thinking: metrics.has_thinking,
                        thinking_bytes: metrics.thinking_bytes,
                        llm_calls: 1,
                        ..TurnEndCtx::new(
                            turn_ctx.session_id,
                            turn_ctx.turn_count,
                            turn_ctx.turn_start,
                            turn_ctx.model,
                            turn_ctx.user_input,
                            RunOutcome::Completed,
                        )
                    })
                    .await;
                    return Ok(TurnFlow::Done(RunOutcome::Completed));
                }
                GuardEffect::Stop { reason } => {
                    // Graceful stop: no guard_fail event, no error built —
                    // turn-end records the outcome so consumers can render
                    // "stopped by guard" with the reason.
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        reason = %reason,
                        "guard decided to stop"
                    );
                    self.fire_turn_end(TurnEndCtx {
                        ttft_ms: metrics.ttft_ms,
                        llm_duration_ms: metrics.llm_duration_ms,
                        usage: metrics.usage,
                        text_length: metrics.text_len,
                        has_thinking: metrics.has_thinking,
                        thinking_bytes: metrics.thinking_bytes,
                        llm_calls: 1,
                        ..TurnEndCtx::new(
                            turn_ctx.session_id,
                            turn_ctx.turn_count,
                            turn_ctx.turn_start,
                            turn_ctx.model,
                            turn_ctx.user_input,
                            RunOutcome::Stopped {
                                reason: reason.clone(),
                            },
                        )
                    })
                    .await;
                    return Ok(TurnFlow::Done(RunOutcome::Stopped { reason }));
                }
                GuardEffect::Fail { error } => {
                    tracing::warn!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        error = %error,
                        "guard decided to fail"
                    );
                    self.fire_guard_fail(turn_ctx, metrics, &error).await;
                    return Ok(TurnFlow::Done(RunOutcome::Failed { error }));
                }
                GuardEffect::RetryTurn => {
                    // Out of contract here (on_turn paths commit or have no
                    // ladder to fall to) — never discard a committed response.
                    tracing::warn!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        "RetryTurn from on_turn is not actionable (response already committed) — continuing"
                    );
                    needs_turn_end = true;
                }
                GuardEffect::RewriteHistory(op) => {
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        ?op,
                        "guard rewrote history"
                    );
                    self.with_session_mut(turn_ctx.session_id, |session| {
                        session.apply_history_op(&op);
                    })
                    .await?;
                    needs_turn_end = true;
                }
                GuardEffect::DisableThinking { nudge } => {
                    self.with_session_mut(turn_ctx.session_id, |session| {
                        session.run_state.thinking_disabled_for_rest_of_run = true;
                        session.push_message(MessageRole::User, &nudge);
                    })
                    .await?;
                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        "thinking disabled by guard"
                    );
                    needs_turn_end = true;
                }
                GuardEffect::RestoreThinking => {
                    let original = self
                        .session_manager
                        .session_or_err(turn_ctx.session_id)
                        .await
                        .map(|s| s.run_state.original_thinking_enabled)
                        .unwrap_or(false);

                    self.with_session_mut(turn_ctx.session_id, |session| {
                        session.run_state.thinking_disabled_for_rest_of_run = !original;
                    })
                    .await?;

                    tracing::info!(
                        session_id = turn_ctx.session_id.id,
                        turn = turn_ctx.turn_count,
                        thinking_enabled = original,
                        "thinking restored by guard"
                    );
                }
                GuardEffect::Notice { kind, text } => {
                    self.notice.send(kind, "guard", text);
                    needs_turn_end = true;
                }
            }
        }
        if needs_turn_end {
            self.fire_turn_end(TurnEndCtx {
                ttft_ms: metrics.ttft_ms,
                llm_duration_ms: metrics.llm_duration_ms,
                usage: metrics.usage,
                text_length: metrics.text_len,
                has_thinking: metrics.has_thinking,
                thinking_bytes: metrics.thinking_bytes,
                llm_calls: 1,
                ..TurnEndCtx::new(
                    turn_ctx.session_id,
                    turn_ctx.turn_count,
                    turn_ctx.turn_start,
                    turn_ctx.model,
                    turn_ctx.user_input,
                    RunOutcome::Continuing,
                )
            })
            .await;
        }
        Ok(TurnFlow::Continue)
    }
}
