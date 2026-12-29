# Changelog

All notable changes to `agent-base` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.17.1] - 2026-12-29

### Fixed

- **A blocked tool call is attributed to that one call, not its batch-mates.**
  `AgentError::ToolBlocked` now carries the tool name (`{ tool, msg }`), and
  the executor's failed-calls list names only the blocked call — the batch
  results that did run stand. Previously a policy block fell through to the
  batch list and the model read its own valid results as failed and
  re-issued side-effectful calls (session 20261214_f6ea33f0).

## [0.17.0] - 2026-12-28

### Added

- **`ToolSearch::set_defs` and `ToolRegistry::tool_defs`.** The dispatch
  layer can read the tool definitions a face exposes and hand a prepared
  set back, so a host can mount aliases and hidden names without
  rebuilding the registry from scratch.

### Fixed

- **The opener answers from the registry catalog.** A resident tool now
  says "already mounted", never "not mountable".

## [0.16.5] - 2026-12-26

### Fixed

- **An exact repeat stops counting as progress.** The churn ledger (step
  identity + result class) now contributes nothing for a withheld receipt,
  a failure, or the same call identity returning the same content hash it
  already returned — while a first-time call identity still counts even
  when its result text recycles an earlier hash (write-family receipts are
  path-only, so an edit sweep hashes identically while doing real work).

- **A pushed tool result carries its tool name.** `ChatMessage::tool` drops
  the name and every engine push went through it, so a persisted Tool row
  could not attribute its result inside a parallel block.
  `push_tool_result` now reads the name from the issuing Assistant's
  `tool_calls`.

- **A rollback's injected message carries the synthetic marker**, so
  machine-composed text never sits on the user's seat.

### Fixed
- Churn window closes with a history replacement: a `CompactionKind::Reset`
  now re-arms the per-session window, so a re-read the rotated history itself
  invited (a residue line says "call view_image(path) to re-inspect") no longer
  counts as a stale repeat. Appends (`Reminder`/`Fallback`) leave the window
  intact.

## [0.16.3] - 2026-12-13

### Added
- `SteerMessage`: queued steering messages carry image chips to the next tool boundary
- Churn detector (空转 v1): window/signatures/episode triggers; `churn_count` on TurnContext/RunState
- Three-tier purpose injection, call gate, ordered activation
- `AgentBuilder::llm_ttfb_timeout` / `LlmEngine::with_ttfb_timeout`; TTFB watchdog default 600s
- agent-types: `GuardCtx.total_reasoning_only_turns`, `RunState.withheld_count`

### Fixed
- Tool output budget clamped to the withhold threshold


## [0.16.2] - 2026-12-04

### Added
- **A tool call can say WHY it happens.** A tool definition may require a
  `purpose` parameter — one short phrase naming the reason for the call.
  The kernel owns the single injection throat (`render_tool_definition`); the
  product owns WHICH tools are writes, through a `PurposePolicy` it builds
  from its own classification table. The kernel never learns that any
  particular tool is a write.

  The injected body is deliberately bare (`{"type": "string"}`, no
  description) and deliberately has no `maxLength`: schema-keyword dialect
  differences are a known wire hazard — an unknown keyword 400s the whole
  request. Length discipline is prompt guidance plus audit-side truncation.

  `default_required` is the fail-safe: a tool nobody classified counts as a
  write until explicitly downgraded. A product that leaves the policy off
  entirely sees no injection at all.

- **Large output can be withheld, and the tool may negotiate for it.**
  Three gates now, where there was one: the tool's own `max_output_chars` →
  withholding negotiation → the engine's 16K whole-message refusal. The
  negotiation is not a wall: repeating the IDENTICAL call releases the
  result, and an explicit opt-in flag releases it too. The receipt prices
  the acceptance; the context accounting bills it — one estimator, pinned
  against both entry points so a hand-rolled formula on either side, or a
  fork between them, goes red.

### Changed
- **Dependency requirements bumped.** `llm-trait` 0.2.0 → 0.3.0 and
  `llm-unified` 0.3.0 → 0.3.2, keeping the family on a single version of
  each crate.

## [0.16.1] - 2026-11-22

### Fixed
- **A run that hits the turn cap still delivers what it found.** The cap
  used to end the run before the final model call, so a child that ran out
  of turns handed its parent a bare "max turns exceeded" and every finding
  was discarded. The cap now runs one text-only synthesis turn first and
  writes the report as the run's final answer, then ends honestly with the
  same `MaxTurnsExceeded` outcome. A failed or empty synthesis call falls
  back to the old hard stop — the salvage is best-effort, never a new
  failure mode.

- **Tool-call argument scrubbing visits every value.** The scrub walked a
  JSON array or object with an `any`-style short circuit: the first clean
  element ended the walk, and the remaining (still dirty) elements were
  never touched, so leaked template tags could still reach a tool. The walk
  is now bitwise, so every element is visited.

### Changed
- **Tests run on every release platform.** CI builds and runs the test
  suite on Linux, macOS and Windows instead of Linux alone — platform-only
  breaks (a Windows-only path bug, a Windows-only build failure) used to
  reach users because nothing upstream caught them. A new `platform-gate`
  job rejects hand-rolled `HOME` / `USERPROFILE` environment lookups at
  any call site: home resolution goes through `dirs::home_dir()` or the
  repo's own home helper, so the Windows path (where only `USERPROFILE` is
  set) cannot be missed again.

## [0.16.0] - 2026-11-20

### Added
- **A corrupt turn is discarded whole, and the model is asked again.** A
  provider can cut a tool call's argument stream mid-JSON and still report
  the turn as complete. The response now behaves like a transaction: a
  structurally corrupt batch is detected by shape (never by provider
  metadata), the whole response is discarded before anything is committed
  or executed, and the LLM is re-asked from the untouched history. The
  guard seam decides; the kernel executes. `agent-types` gains the signal
  vocabulary — `StreamIntegrity`, `GuardDecision::RetryTurn`, and the
  `GuardCtx` facts `integrity`, `has_visible_text`, `has_thinking`,
  `silent_retries_in_round`.

- **A tool can be deferred by name, whatever order it arrives in.**
  `ToolRegistry::defer` records the intent and `register_arc` applies it, so
  a tool is deferred whether it is registered directly, arrives from a
  factory at build time, or comes from a plugin. `ActivateTool` stays
  `Direct` — nothing can be opened if the opener is not mounted.

### Changed
- **A model without vision gets words about the picture, never pixels.** The
  wire copy normalizes modality: the message says a picture existed and how
  to recover it, while the session history keeps the originals — so a
  hot-swap to a vision model sees the picture again for free.

- **Breaking (dependency):** `agent-types` requirement bumped from 0.8.0 to
  0.9.0, alongside the new `StreamIntegrity` vocabulary.

### License
- **Dual-licensed as MIT OR Apache-2.0.**

## [0.15.0] - 2026-11-16

### Added
- **A tool can wait for the model to ask for it.** A `Deferred` tool is
  named in the roster but costs the request nothing until it is opened:
  `ActivateTool` opens a tool by name, and `ToolActivation` carries the
  set of names the session has opened so far. `Tool::should_activate`
  now defaults to "has the model asked for this by name?" instead of
  always saying yes — a session that registers a hundred tools no longer
  sends a hundred schemas to every request. `AgentBuilder::defer_tool`
  re-wraps a registered tool, and `with_tool_activation` hands the
  session's set to the engine.

- **Every tool definition passes one place on the way out.** The schema
  crosses `schema_budget` at the LLM boundary, which is the only place
  every definition is guaranteed to pass — so that is where a per-tool
  ceiling belongs. Best-effort by design: a tool whose schema cannot be
  trimmed is still sent.

- **The engine may claim that the conversation prefix is cacheable.**
  `build_chat_request` sets `cache_through` on the request, naming the
  stable prefix rather than guessing where it ends.

- **The engine may claim that the model may batch its tool calls.**
  `build_chat_request` sets `parallel_tool_calls` on the request. This is
  the OpenAI-side lever only — the Anthropic-shaped request has nowhere to
  put the claim, because that protocol has no such field.

### Changed
- **Breaking (dependency):** `agent-types` requirement bumped from 0.7.0
  to 0.8.0, `llm-trait` from 0.1.5 to 0.2.0 and `llm-unified` from 0.2.0
  to 0.3.0, keeping the family on a single version of each crate. The
  trait's public structs gained fields, so consumers that built them
  exhaustively must be recompiled against the new versions.

## [0.14.0] - 2026-11-14

### Added
- **A notice can say "look at this" without saying "this failed."**
  `NoticeKind` gains an `Attention` variant (amber) beside `Warning` (red).
  The two answer different questions: red means something broke, amber means
  a state change the human owns — a task blocked on a prompt, a decision
  waiting. A product that only had `Warning` had to paint "waiting for you"
  the same red as "this died", and the user learned to ignore both.

### Changed
- **Breaking (dependency):** `agent-types` requirement bumped from 0.6.0 to
  0.7.0. The new enum variant is additive at the type level but breaks any
  downstream `match` on `NoticeKind` that is not exhaustive — the whole family
  is republished in one chain so a single `agent-types` version stays on the
  graph.



## [0.13.0] - 2026-11-09

### Added
- **Images fit the wire, or the request is refused with the numbers.**
  `image_ops` is the single source of truth for "is these bytes a picture,
  how big is it, does it fit": magic-byte sniffing (never a named MIME type),
  header-only dimension reads, downscale-to-fit, and the budget — longest
  edge 1568px, 3.5MB per image on the wire, 12MB per message. The engine
  applies it before the request leaves, and an over-budget message is
  refused whole (with the offending dimensions named) instead of being
  silently truncated.
- **The react-loop guard has one entry point.** `ReactLoopGuard::on_turn` is
  the single seam a runtime calls; the guard may trust the scene hints it is
  handed or re-detect for itself, and it can hold a notice handle and the
  live provider handle.

### Changed
- **Breaking (dependency):** `llm-unified` requirement bumped from 0.1.5 to
  0.2.0 (`ModelRegistry::lookup_known` — a lookup that admits when it does
  not know a model).
- The react loop, the tool engine and the session store moved into modules
  (`engine/runtime/react/`, `engine/runtime/tool_engine/`, `engine/session/`).
  Internal reorganization, no API change.

### Fixed
- **A typed tool argument error names the missing field** instead of
  reporting a generic decode failure.
- **Machine-composed input is pushed as a synthetic user turn**, so replayed
  or injected context is distinguishable from what the human typed.

### agent-types 0.6.0 (published alongside)

- **`AskAnswer::Clarify`** — the user answered a picker with a question
  instead of a choice. `text` carries their words verbatim, the picker is
  gone, and the model answers the question before carrying on. JSON written
  before the variant existed still parses byte-identically.

## [0.11.0] - 2026-10-24

### Added
- **Per-call timeout budget reaches the pipeline watchdog** —
  `Tool::call_timeout_ms(args)` surfaces a per-call `timeout_ms` argument
  (default `timeout_ms()`; `Some(0)` is unbounded) and `DefaultPipeline`
  resolves the per-call budget first, then tool/config defaults. Previously
  the watchdog armed only from the tool-level timeout, so a per-call budget
  (execute_command's 660s) was killed at the 600s framework default before
  its own fuse could fire.
- **`RunState.awaiting_human` / `GuardCtx.awaiting_human`** (`agent-types`
  0.4.0) — the latest tool batch parked on a human step (a design-canvas
  screen awaiting a pick) and no tool ran after it: the run is *waiting for
  the user*, not an incomplete task. Tracked per batch (assignment, not
  accumulation) and recorded before failure early-returns, so a mixed batch
  (parked call plus a failed one) still carries the park.

### Changed
- Repeat-tool-limit nudge reworded to cover identical repetition generally
  (it named polling `list_agents` specifically).

## [0.10.0] - 2026-10-18

### Added
- **`ExecClock` / `ExecPauseGuard`** — a pause-aware execution clock on
  `ToolContext` (`ToolContext::new` for host-initiated tool execution).
  Tool-call timeouts now count only active time: waiting on a human (approval
  prompts, paused runs) is excluded from the budget, and a pause mid-call keeps
  the rest of the budget intact.

### Fixed
- **Self-registering tools no longer deadlock.** The tool registry is taken
  under a short-lived read lock (an `Arc<dyn Tool>` snapshot) before the
  pipeline runs, so a tool that registers another tool mid-call no longer
  blocks forever on the write side — and the newly registered tool hot-refreshes
  into the next round's definitions. Covers both serial and parallel execution
  paths.
- Panics inside parallel tool execution are contained instead of tearing down
  the engine loop.

## [0.9.0] - 2026-10-07

### Added
- **`ToolCallDraft`** — liveness events while tool-call arguments stream in
- **Notice types** with engine channel; `UserEvent::Notice` dual-written to the
  event bus with self-echo suppression

### Fixed
- Record `thinking_bytes` on tool-call turns; log compaction entries carry
  their kind

## [0.8.0] - 2026-09-27

### Added
- **Truncated tool-call salvage** (`react/text_toolcall.rs`): recovers tool calls
  leaked into the text channel as template markup (parameter-style, closing tag
  optional, and Hermes JSON blocks) when native tool-call args are truncated
  mid-stream. `build_arguments()` validates schema-required fields and coerces
  scalar types; the truncation guard salvages per-call by name before strike
  accounting — recovered args execute instead of burning a re-issue strike.
  Skipped under `finish_reason=length`; schema-invalid leaks keep the re-issue
  path. `tool_engine::tool_schema()` read accessor; truncation WARN logs now
  carry an `args_preview` (first 80 chars, debug-escaped).
- **`ApprovalRequest.source`** (`agent-types` 0.2.0): optional requesting-agent
  path (e.g. `root/coder-1`); legacy callers leave it `None` and old JSON
  deserializes unchanged (`#[serde(default)]`). `SourcedApprovalHandler` fills it
  from `ctx.agent_path`.
- **Per-session approval cache isolation**: the allow-always cache is scoped per
  session — a child's "always" no longer leaks to the parent or siblings.

### Changed
- Bump `agent-types` to 0.2.0 (adds `ApprovalRequest.source`; struct-literal
  construction sites must add the field).

## [0.7.0] - 2026-09-18

### Added
- **`RepeatToolLimitMiddleware`** + `RepeatToolLimitConfig`: breaks repeated
  identical tool-call loops (e.g. polling) with a configurable nudge→block
  escalation (default nudge at 5, block at 10).
- **Ephemeral-input turns** + session prompt surgery for skill injection:
  `ChatMessage::User` gains `ephemeral: bool` for one-shot context that is
  stripped after the LLM turn; `AgentRuntime::inject_prompt()` splices content
  into the session at Continue points.

### Fixed
- Scope `MutexGuard` in tests to avoid holding across await points (clippy).
- Exclude `fuzz/` from published crate.

## [0.6.0] - 2026-09-11

### Added
- **Cancellable LLM streaming + TTFB timeout**: `stream_cancellable` selects over
  cancel token and a 60 s TTFB timeout; silently-hung connections surface as
  retryable `AgentError::Llm` instead of hanging forever.
- **`model_override`** on `LlmEngine` and `AgentRuntime` (`set_model_override()`
  / `get_model_override()`): sub-agents can specify their model tier (e.g.
  `"lite"`); the override is applied to every `ChatRequest` before dispatch.
- **`ContextCompaction` trait** + `ContextWindowManager`: trait refinement with
  `plan_runner` integration and a compact hook at Continue points in `turn_loop`.
  Session checkpoint support in `engine::session`.

### Changed
- `turn_loop` and `tool_engine` refactored for cleaner control flow and
  orchestration outcome handling.
- Clippy: removed redundant closure in `turn_loop.rs`.

## [0.6.0] - 2026-09-11

### Added
- **Cancellable LLM streaming + TTFB timeout**: `stream_cancellable` selects over
  cancel token and a 60 s TTFB timeout; silently-hung connections surface as
  retryable `AgentError::Llm` instead of hanging forever. Cancel token is
  threaded through `chat_stream` and `run_llm_turn_with_retry`.
- **`model_override`** on `LlmEngine` and `AgentRuntime`: `set_model_override()`
  / `get_model_override()` let sub-agents specify their model tier (e.g.
  `"lite"`); the override is applied to every `ChatRequest` before dispatch.
- **`ContextCompaction` trait** + `ContextWindowManager`: trait refinement with
  `plan_runner` integration and a compact hook at Continue points in `turn_loop`.
  `tool_engine` orchestration outcome and error handling improved.
- Session checkpoint support in `engine::session`.

### Changed
- `turn_loop` and `tool_engine` refactored for cleaner control flow.
- Clippy: removed redundant closure in `turn_loop.rs`.

## [0.5.0] - 2026-09-06

### Added
- Truncation circuit breaker: when a tool-call loop hits the token-truncation
  guard repeatedly, the run is redirected with guidance instead of being killed,
  preventing the re-issue death spiral.
- Partial execution of valid tool_calls when truncation strikes: tool calls
  whose arguments fit are still executed; only the oversized ones are rejected.
- `Content::Detail` — structured tool-result metadata (e.g. multi-agent
  tool-result details) alongside the plain text payload.
- `thinking_bytes` / total thinking byte tracking on `TurnContext` for
  reasoning-token accounting.
- `GuardCtx` now exposes the rejected-tool-call state so downstream guards can
  react to rejections instead of re-judging completion.

### Fixed
- Truncation guard now catches empty (`{}`) arguments for tools whose schema
  requires fields (`args_len = 0` no longer bypasses the check).
- Streaming no longer suppresses text/thought events that arrive after a
  `tool_call` chunk.
- Deduplicated event delivery in parallel orchestration (child-agent events
  could previously be emitted twice).
