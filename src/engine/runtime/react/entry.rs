use std::sync::{Arc, Mutex};

use tokio::sync::broadcast;

use crate::engine::executor::INTERRUPTED_SUMMARY;
use crate::engine::middleware::UserMessageCtx;
use crate::engine::runtime::is_self_echo_user_event;
use crate::engine::runtime::plan_runner::RuntimeCore;
use crate::types::{
    ActionFormat, ActionOutcome, AgentError, AgentResult, CheckpointData, CheckpointStep,
    ImageAttachment, MessageRole, RunOutcome, RuntimeEvent, SessionId,
};

/// Drain events from a `broadcast::Receiver` and invoke a `Mutex<FnMut>` callback
/// for each one.
///
/// Run-local `UserEvent` self-echoes (see
/// [`is_self_echo_user_event`](crate::engine::runtime::is_self_echo_user_event))
/// are dropped — the publisher already rendered them to `on_event`.
pub(super) fn drain_locked<F>(
    event_rx: &mut broadcast::Receiver<RuntimeEvent>,
    on_event: &Mutex<F>,
) -> AgentResult<()>
where
    F: FnMut(RuntimeEvent) -> AgentResult<()>,
{
    let events: Vec<RuntimeEvent> = {
        let mut buf = Vec::new();
        loop {
            match event_rx.try_recv() {
                Ok(ev) => buf.push(ev),
                Err(broadcast::error::TryRecvError::Empty) => break,
                Err(broadcast::error::TryRecvError::Lagged(n)) => {
                    tracing::warn!(skipped = n, "EventBus consumer lagged, events dropped");
                    continue;
                }
                Err(broadcast::error::TryRecvError::Closed) => break,
            }
        }
        buf
    };
    if !events.is_empty()
        && let Ok(mut cb) = on_event.lock()
    {
        for ev in events {
            if is_self_echo_user_event(&ev) {
                continue;
            }
            cb(ev)?;
        }
    }
    Ok(())
}

/// Publish the terminal `RunCancelled` on the event bus, then loop it back to
/// the run's own `on_event` callback via [`drain_locked`] — the same delivery
/// contract as `RunFinished` (bus first, loopback second). External
/// subscribers (`subscribe_runtime_events`) must see the cancellation; the
/// run's recorder gets its copy from the loopback like every other event.
fn emit_run_cancelled<F>(
    runtime: &RuntimeCore,
    session_id: &SessionId,
    event_rx: &mut broadcast::Receiver<RuntimeEvent>,
    on_event: &Mutex<F>,
) -> AgentResult<()>
where
    F: FnMut(RuntimeEvent) -> AgentResult<()>,
{
    runtime.event_bus.emit(RuntimeEvent::RunCancelled {
        session_id: session_id.clone(),
        agent_id: None,
        trace_id: None,
    });
    drain_locked(event_rx, on_event)
}

/// Provenance of a turn's user input: how it is pushed into the transcript
/// (and what the rotation trail may later carry into a fresh window).
enum UserInputKind {
    /// A real user submit — the task trail.
    Real,
    /// An ephemeral skill body: visible this turn only, stripped at turn end.
    Ephemeral,
    /// Machine-composed input on the user role (notices, wakes): the model
    /// treats it like a user turn, but it is never the user's own words.
    Synthetic,
}

impl RuntimeCore {
    pub async fn run<F>(&self, session_id: SessionId, on_event: F) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        // Reset cancel token for this run
        self.reset_cancel();
        // Notice pump (Batch E): drop leftovers from before this run so they
        // can never be stamped with this run's session id.
        self.discard_pending_notices();
        // Churn windows (空转 v1): a fresh run starts a fresh window — the
        // count lives in RunState and survives the boundary.
        self.churn.reset_window(&session_id);

        let span = tracing::info_span!("agent_run", session_id = session_id.id);
        let _enter = span.enter();

        let mut event_rx = self.event_bus.subscribe();
        let on_event = Arc::new(Mutex::new(on_event));

        if let Err(e) = self.validate_session(&session_id).await {
            tracing::warn!(session_id = session_id.id, error = %e, "session validation failed");
            self.event_bus.emit(RuntimeEvent::RunFinished {
                session_id: session_id.clone(),
                agent_id: None,
                trace_id: None,
            });
            drain_locked(&mut event_rx, &on_event)?;
            return Err(e);
        }

        tracing::debug!(session_id = session_id.id, "agent run start");
        let user_input_owned = self
            .with_session_mut(&session_id, |session| {
                session
                    .chat_messages()
                    .last()
                    .and_then(|m| match m {
                        crate::types::ChatMessage::User { content, .. } => Some(content.clone()),
                        _ => None,
                    })
                    .unwrap_or_default()
            })
            .await?;

        // Apply user message middleware (same as run_turn)
        let user_input_owned = self
            .apply_user_message_mw(&session_id, user_input_owned)
            .await?;

        // Reset run state for the new turn
        self.with_session_mut(&session_id, |session| {
            session.run_state.reset_for_new_run();
        })
        .await?;

        let all_user_inputs = self.collect_user_inputs(&session_id).await?;

        let result = self
            .run_react_loop(
                &session_id,
                &user_input_owned,
                0,
                &mut event_rx,
                on_event.clone(),
                &all_user_inputs,
            )
            .await;

        // Notice pump (Batch E): deliver pending notices before any
        // terminal event (RunFinished / RunCancelled), on every exit path.
        self.drain_notices(&session_id, &on_event)?;

        // Emit RunCancelled if cancelled, RunFinished otherwise (same as run_turn)
        match &result {
            Ok((RunOutcome::Cancelled, _)) => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            Err(e) if e.is_cancelled() => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            _ => {
                // Notice pump (Batch E): deliver guard/mechanism notices
                // before the terminal event. Pure addition — no existing
                // branch is touched.
                self.drain_notices(&session_id, &on_event)?;
                self.event_bus.emit(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                drain_locked(&mut event_rx, &on_event)?;
            }
        }

        // Turn end: clean up ephemeral messages (including on error paths, to
        // avoid ephemeral residue leaking into persistence)
        if let Err(e) = self
            .with_session_mut(&session_id, |session| {
                session.remove_ephemeral_messages();
            })
            .await
        {
            tracing::warn!(error = %e, "failed to clean up ephemeral messages");
        }

        let (outcome, _turn_count) = result?;
        Ok(outcome)
    }

    pub async fn run_turn<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        self.run_turn_impl(
            session_id,
            user_input,
            UserInputKind::Real,
            Vec::new(),
            on_event,
        )
        .await
    }

    /// Like `run_turn`, but the user message carries pictures (the paste
    /// pipeline's face): the images ride the message through the existing
    /// vision channel as [`ImageAttachment`]s. They land in the session's
    /// history with the text — the wire budget shrinks and judges them at
    /// send time.
    pub async fn run_turn_with_images<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        images: Vec<ImageAttachment>,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        self.run_turn_impl(
            session_id,
            user_input,
            UserInputKind::Real,
            images,
            on_event,
        )
        .await
    }

    /// Like `run_turn`, but the user input is pushed as an **ephemeral**
    /// message: the LLM sees it for this turn only, then the existing
    /// turn-end cleanup removes it from memory and persistence. Used for
    /// skill-body injection. Note: the turn leaves NO trace in conversation
    /// history — neither the body nor any command (hosts that need a trail
    /// keep it in their own turn log).
    pub async fn run_turn_ephemeral_input<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        self.run_turn_impl(
            session_id,
            user_input,
            UserInputKind::Ephemeral,
            Vec::new(),
            on_event,
        )
        .await
    }

    /// Like `run_turn`, but the input is **synthetic**: machine-composed
    /// input on the user role (a background-task wake, a child-result batch).
    /// The model treats it like a user turn — the transcript keeps it — but
    /// the message carries the synthetic flag, so context rotation never
    /// carries it into a fresh window as the user's task trail.
    pub async fn run_turn_synthetic_input<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        self.run_turn_impl(
            session_id,
            user_input,
            UserInputKind::Synthetic,
            Vec::new(),
            on_event,
        )
        .await
    }

    async fn run_turn_impl<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        input_kind: UserInputKind,
        images: Vec<ImageAttachment>,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        // Reset cancel token for this turn
        self.reset_cancel();
        // Notice pump (Batch E): drop leftovers from before this run so they
        // can never be stamped with this run's session id.
        self.discard_pending_notices();
        // Churn windows (空转 v1): a fresh run starts a fresh window — the
        // count lives in RunState and survives the boundary.
        self.churn.reset_window(&session_id);

        let span = tracing::Span::current();
        let _guard = span.enter();
        tracing::info!(session_id = session_id.id, user_input = %user_input, "agent turn start");
        drop(_guard);

        let mut event_rx = self.event_bus.subscribe();
        let on_event = Arc::new(Mutex::new(on_event));

        let user_input_owned = match self
            .apply_user_message_mw(&session_id, user_input.to_string())
            .await
        {
            Ok(u) => u,
            Err(e) => {
                let _ = on_event.lock().unwrap()(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                return Err(e);
            }
        };

        // Turn-input size gate (the safety valve's visible face): the valve
        // pops an oversized message at push time, which for the turn's own
        // input means the user's words silently vanish and the turn runs on
        // nothing. Refuse the turn BEFORE the push instead, with the size
        // spelled out — the same voice as the image budget's "NOT sent".
        {
            let est = crate::engine::context::ContextWindowManager::user_message_tokens(
                &user_input_owned,
                &images,
            );
            let limit = self.config.read().await.session.max_message_tokens;
            if let Some(max) = limit
                && est > max
            {
                let _ = on_event.lock().unwrap()(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                return Err(AgentError::llm(format!(
                    "message NOT sent - too large for one turn (about {est} tokens, limit {max}); \
                     split it into smaller messages or send the pictures across fewer turns"
                )));
            }
        }

        // Reset the run-level counting state for the new turn
        if let Err(e) = self
            .with_session_mut(&session_id, |session| {
                session.run_state.reset_for_new_run();
            })
            .await
        {
            let _ = on_event.lock().unwrap()(RuntimeEvent::RunFinished {
                session_id: session_id.clone(),
                agent_id: None,
                trace_id: None,
            });
            return Err(e);
        }

        // The push closure also snapshots the counting state: the checkpoint
        // line co-writes 账 (step) + 数 (RunState) in one write (D5+OV-11).
        let run_state = match self
            .with_session_mut(&session_id, |session| {
                match input_kind {
                    UserInputKind::Real => {
                        if images.is_empty() {
                            session.push_message(MessageRole::User, &user_input_owned);
                        } else {
                            // The paste pipeline's face: the pictures ride the
                            // user message through the vision channel.
                            session.push_user_message_with_images(&user_input_owned, images);
                        }
                    }
                    UserInputKind::Ephemeral => {
                        session.push_message_ephemeral(MessageRole::User, &user_input_owned);
                    }
                    UserInputKind::Synthetic => {
                        session.push_user_synthetic(&user_input_owned);
                    }
                }
                session.run_state.clone()
            })
            .await
        {
            Ok(run_state) => run_state,
            Err(e) => {
                let _ = on_event.lock().unwrap()(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                return Err(e);
            }
        };

        self.event_bus.emit(RuntimeEvent::Checkpoint {
            session_id: session_id.clone(),
            checkpoint: Box::new(CheckpointData::new(
                session_id.clone(),
                user_input_owned.clone(),
                CheckpointStep::AfterUserInput,
                0,
                ActionFormat::ToolCall,
                run_state,
            )),
            agent_id: None,
            trace_id: None,
        });

        tracing::info!(
            session_id = session_id.id,
            "run_turn: entering run_react_loop"
        );
        let all_user_inputs = self.collect_user_inputs(&session_id).await?;
        let result = self
            .run_react_loop(
                &session_id,
                &user_input_owned,
                0,
                &mut event_rx,
                on_event.clone(),
                &all_user_inputs,
            )
            .await;

        // Notice pump (Batch E): deliver pending notices before any
        // terminal event (RunFinished / RunCancelled), on every exit path.
        self.drain_notices(&session_id, &on_event)?;

        // Emit RunCancelled event if cancelled
        match &result {
            Ok((RunOutcome::Cancelled, _)) => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            Err(e) if e.is_cancelled() => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            _ => {}
        }

        // Clean up ephemeral messages
        if let Err(e) = self
            .with_session_mut(&session_id, |session| {
                session.remove_ephemeral_messages();
            })
            .await
        {
            tracing::warn!(error = %e, "failed to clean up ephemeral messages");
        }

        // Emit RunFinished on any non-cancelled error so event listeners
        // know the turn ended.
        let (outcome, turn_count) = match result {
            Ok((RunOutcome::Cancelled, _)) => return Ok(RunOutcome::Cancelled),
            Ok(tuple) => {
                // The loop no longer emits RunFinished on completion; emit it
                // here once so listeners see a single terminal event.
                // Notice pump (Batch E): deliver guard/mechanism notices
                // before the terminal event. Pure addition.
                self.drain_notices(&session_id, &on_event)?;
                self.event_bus.emit(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                drain_locked(&mut event_rx, &on_event)?;
                tuple
            }
            Err(e) if e.is_cancelled() => {
                return Err(e);
            }
            Err(e) => {
                let _ = on_event.lock().unwrap()(RuntimeEvent::RunFinished {
                    session_id: session_id.clone(),
                    agent_id: None,
                    trace_id: None,
                });
                return Err(e);
            }
        };

        tracing::info!(
            session_id = session_id.id,
            turn_count,
            "agent turn completed"
        );
        Ok(outcome)
    }

    pub async fn run_turn_collect(
        &self,
        session_id: SessionId,
        user_input: &str,
    ) -> AgentResult<(Vec<RuntimeEvent>, RunOutcome)> {
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = events.clone();
        let outcome = self
            .run_turn(session_id, user_input, move |event| {
                events_clone.lock().unwrap().push(event);
                Ok(())
            })
            .await?;
        let events = Arc::try_unwrap(events).unwrap().into_inner().unwrap();
        Ok((events, outcome))
    }

    pub async fn resume_from_checkpoint<F>(
        &self,
        checkpoint: CheckpointData,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        // T5 persistence contract: backend affinity is pinned on the
        // checkpoint; cross-backend resumes are refused with the mismatch
        // spelled out. A runtime resumes every action format it is assembled
        // with (T10c) — one session may interleave tool-call turns with a
        // mounted backend's turns — and refuses a pin naming a backend it
        // does not carry.
        checkpoint
            .verify_for_resume_any(&self.resume_formats().await)
            .map_err(AgentError::Checkpoint)?;

        // Reset cancel token for this resume
        self.reset_cancel();
        // Notice pump (Batch E): drop leftovers from before this run so they
        // can never be stamped with this run's session id.
        self.discard_pending_notices();

        let session_id = checkpoint.session_id.clone();
        // Churn windows (空转 v1): a fresh run starts a fresh window — the
        // count lives in RunState (restored from the checkpoint) and survives
        // the boundary.
        self.churn.reset_window(&session_id);
        let user_input = checkpoint.user_input.clone();
        let turn_count = checkpoint.turn_count;

        tracing::info!(session_id = session_id.id, turn_count, step = ?checkpoint.step, "resuming from checkpoint");

        // D5+OV-11: counting restores trust the persisted value — the
        // RunState co-written in this very checkpoint — never a recount from
        // messages (the assistant lens counts call attempts, not executed
        // actions, and lies for replayed/synthesized history). Pre-T7
        // checkpoints carry no state (不猜不回填): those sessions keep whatever
        // counting state they loaded with and fall back to the old-format paths.
        if let Some(run_state) = checkpoint.run_state.clone() {
            self.with_session_mut(&session_id, |session| {
                session.run_state = run_state;
            })
            .await?;
        }

        let mut event_rx = self.event_bus.subscribe();
        let on_event = Arc::new(Mutex::new(on_event));

        // D3 observation replay (T6): a resumed batch is never re-executed —
        // side effects stay one-shot. Completed batches replay their stored
        // observation verbatim; a dangling batch (crash window) gets synthetic
        // fates (已中断/未执行) so the model sees plainly that nothing ran.
        let batch = match &checkpoint.step {
            CheckpointStep::BeforeActions { actions } => Some((actions, None)),
            CheckpointStep::AfterActions {
                actions,
                observation,
            } => Some((actions, observation.as_ref())),
            CheckpointStep::AfterUserInput | CheckpointStep::BeforeLlm { .. } => None,
        };
        if let Some((actions, recorded)) = batch {
            if checkpoint.backend == ActionFormat::ToolCall {
                let executor =
                    super::tool_executor::ToolCallExecutor::new(self, session_id.clone());
                let tool_calls = super::tool_executor::actions_to_triples(actions);
                // T5 mark: pre-M3 `AfterToolCalls { results }` summaries are
                // recorded evidence — replayed as-is, never rewritten.
                let legacy = checkpoint
                    .migrated_from
                    .as_ref()
                    .map(|m| m.legacy_results.as_slice())
                    .unwrap_or(&[]);
                executor
                    .replay_batch(&session_id, &tool_calls, recorded.cloned(), legacy)
                    .await?;
            } else {
                // Mounted-backend replay (T10c): a recorded observation
                // replays verbatim (backend-neutral, D3); a dangling batch
                // gets synthetic fates in the bound backend's own history
                // shape (OV-4) carrying the kernel's fate vocabulary.
                // Pre-M3 legacy summaries cannot exist under a non-tool pin.
                let Some(backend) = &self.action_backend else {
                    return Err(AgentError::Checkpoint(
                        "resume refused: checkpoint is pinned to a mounted backend's protocol, but this runtime has none mounted".to_string(),
                    ));
                };
                if let Some(observation) = recorded {
                    self.with_session_mut(&session_id, |session| {
                        for msg in &observation.history_messages {
                            session.push_chat_message(msg.clone());
                        }
                    })
                    .await?;
                } else {
                    let fates: Vec<ActionOutcome> = actions
                        .iter()
                        .map(|a| ActionOutcome {
                            action_id: a.id.clone(),
                            name: a.name.clone(),
                            ok: false,
                            denied: false,
                            summary: INTERRUPTED_SUMMARY.to_string(),
                            details: None,
                        })
                        .collect();
                    let history_messages = backend.lock().await.render_fates(actions, &fates);
                    self.with_session_mut(&session_id, |session| {
                        for msg in &history_messages {
                            session.push_chat_message(msg.clone());
                        }
                    })
                    .await?;
                }
            }
        }

        let all_user_inputs = self.collect_user_inputs(&session_id).await?;

        let result = self
            .run_react_loop(
                &session_id,
                &user_input,
                turn_count,
                &mut event_rx,
                on_event.clone(),
                &all_user_inputs,
            )
            .await;

        // Notice pump (Batch E): deliver pending notices before any
        // terminal event (RunFinished / RunCancelled), on every exit path.
        self.drain_notices(&session_id, &on_event)?;

        // Emit RunCancelled if cancelled, same as run_turn
        match &result {
            Ok((RunOutcome::Cancelled, _)) => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            Err(e) if e.is_cancelled() => {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
            }
            _ => {}
        }

        // Turn end: clean up ephemeral messages (including on error paths)
        if let Err(e) = self
            .with_session_mut(&session_id, |session| {
                session.remove_ephemeral_messages();
            })
            .await
        {
            tracing::warn!(error = %e, "failed to clean up ephemeral messages");
        }

        let (outcome, _final_turn_count) = result?;
        Ok(outcome)
    }

    async fn apply_user_message_mw(
        &self,
        session_id: &SessionId,
        user_input: String,
    ) -> AgentResult<String> {
        let mut ctx = UserMessageCtx {
            session_id: session_id.clone(),
            user_input,
        };
        for mw in &self.middlewares {
            mw.on_user_message(&mut ctx).await?;
        }
        Ok(ctx.user_input)
    }

    /// Managed run with follow-up queue support (P2).
    ///
    /// After the inner turn loop completes naturally (text response, no tool calls),
    /// follow-up messages are drained and a new inner loop is started. This repeats
    /// until no more follow-up messages are queued.
    pub(crate) async fn run_managed<F>(
        &self,
        session_id: SessionId,
        user_input: &str,
        on_event: F,
    ) -> AgentResult<RunOutcome>
    where
        F: FnMut(RuntimeEvent) -> AgentResult<()> + Send + 'static,
    {
        // Reset cancel token for this managed run
        self.reset_cancel();
        // Notice pump (Batch E): drop leftovers from before this run so they
        // can never be stamped with this run's session id.
        self.discard_pending_notices();
        // Churn windows (空转 v1): a fresh run starts a fresh window — the
        // count lives in RunState and survives the boundary.
        self.churn.reset_window(&session_id);

        let span = tracing::info_span!("agent_managed_run", session_id = session_id.id);
        let _enter = span.enter();

        let mut event_rx = self.event_bus.subscribe();
        let on_event = Arc::new(Mutex::new(on_event));

        if let Err(e) = self.validate_session(&session_id).await {
            tracing::warn!(session_id = session_id.id, error = %e, "session validation failed");
            self.event_bus.emit(RuntimeEvent::RunFinished {
                session_id: session_id.clone(),
                agent_id: None,
                trace_id: None,
            });
            drain_locked(&mut event_rx, &on_event)?;
            return Err(e);
        }

        tracing::debug!(session_id = session_id.id, "managed run start");

        // Push initial user message
        self.with_session_mut(&session_id, |session| {
            session.push_message(MessageRole::User, user_input);
        })
        .await?;

        // Apply user message middleware
        let user_input_owned = self
            .apply_user_message_mw(&session_id, user_input.to_string())
            .await?;

        // Reset run state for the new turn
        self.with_session_mut(&session_id, |session| {
            session.run_state.reset_for_new_run();
        })
        .await?;

        // Outer follow-up loop
        let mut current_input = user_input_owned;
        let mut final_outcome;
        let mut total_turns = 0u32;

        let config = self.config_snapshot_async().await;
        let max_turns = config
            .execution
            .max_turns
            .unwrap_or(crate::engine::runtime::DEFAULT_MAX_TURNS);

        loop {
            // Guard against unbounded execution: if follow-up messages
            // keep arriving, break out when the cumulative turn budget is
            // exhausted.
            if total_turns >= max_turns {
                tracing::warn!(
                    session_id = session_id.id,
                    total_turns,
                    max_turns,
                    "managed run: global turn cap reached"
                );
                final_outcome = RunOutcome::MaxTurnsExceeded { turns: total_turns };
                break;
            }

            // Run inner turn loop (steering drained at each iteration inside)
            let all_user_inputs = self.collect_user_inputs(&session_id).await?;
            let result = self
                .run_react_loop(
                    &session_id,
                    &current_input,
                    total_turns,
                    &mut event_rx,
                    on_event.clone(),
                    &all_user_inputs,
                )
                .await;

            // Notice pump (Batch E): deliver pending notices before any
            // terminal event (RunFinished / RunCancelled), on every exit path.
            self.drain_notices(&session_id, &on_event)?;

            // Emit RunCancelled if cancelled
            let is_cancelled = matches!(&result, Err(e) if e.is_cancelled());
            if is_cancelled {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
                self.cleanup_ephemeral(&session_id).await;
                // Safe: we just checked it's Err and cancelled
                return Err(result.unwrap_err());
            }

            // Emit RunCancelled for Ok(Cancelled) outcome
            if let Ok((RunOutcome::Cancelled, _)) = &result {
                emit_run_cancelled(self, &session_id, &mut event_rx, &on_event)?;
                self.cleanup_ephemeral(&session_id).await;
                return Ok(RunOutcome::Cancelled);
            }

            let (outcome, turns) = result?;
            total_turns += turns;
            final_outcome = outcome;

            // Check for follow-up messages
            let follow_up_msgs = self.message_queue.drain_follow_up();
            if follow_up_msgs.is_empty() {
                break;
            }

            tracing::info!(
                session_id = session_id.id,
                count = follow_up_msgs.len(),
                "drained follow-up messages, starting new inner loop"
            );

            for msg in follow_up_msgs {
                self.with_session_mut(&session_id, |session| {
                    // The follow-up queue carries engine continuations, not the
                    // user's typing — synthetic, like every machine-made input.
                    session.push_user_synthetic(&msg);
                })
                .await?;
            }

            // Use an empty input for follow-up continuation (messages are already in session)
            current_input = String::new();
        }

        // Emit RunFinished
        // Notice pump (Batch E): deliver guard/mechanism notices
        // before the terminal event. Pure addition.
        self.drain_notices(&session_id, &on_event)?;
        self.event_bus.emit(RuntimeEvent::RunFinished {
            session_id: session_id.clone(),
            agent_id: None,
            trace_id: None,
        });
        drain_locked(&mut event_rx, &on_event)?;

        // Clean up ephemeral messages
        self.cleanup_ephemeral(&session_id).await;

        Ok(final_outcome)
    }

    /// Collect all user messages from the session (oldest-first).
    async fn collect_user_inputs(&self, session_id: &SessionId) -> AgentResult<Vec<String>> {
        self.with_session_mut(session_id, |session| {
            session
                .chat_messages()
                .iter()
                .filter_map(|m| match m {
                    crate::types::ChatMessage::User { content, .. } => Some(content.clone()),
                    _ => None,
                })
                .collect()
        })
        .await
    }

    /// Remove ephemeral messages from the session, best-effort (warn on failure).
    async fn cleanup_ephemeral(&self, session_id: &SessionId) {
        if let Err(e) = self
            .with_session_mut(session_id, |session| {
                session.remove_ephemeral_messages();
            })
            .await
        {
            tracing::warn!(error = %e, "failed to clean up ephemeral messages");
        }
    }
}
