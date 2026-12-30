//! Text-channel tool-call recovery — complete tool calls that arrived as
//! template markup in `content` instead of the tool-call envelope.
//!
//! Provenance: session 20261230_083d7cee (llm-proxy dumps/requests-2026-12-30
//! request `f0016a0b-…-resp`): MiniMax-M3.1-Flash emitted its next call as a
//! native `invoke` block whose closing tag drifted (`<parameterstyle` closed
//! by a `description` closer), the provider's envelope failed to convert it,
//! and the whole call arrived as `content` with `tool_calls: []`. The engine
//! read the turn as a final answer, the guard closed the run, and the agent
//! stopped mid-investigation. Turn 7 of the same session lost one call of a
//! two-call emission the same way while its sibling converted fine.
//!
//! Brackets in fixture strings are escaped (file discipline — see
//! `PARAM_CLOSE` in `text_toolcall.rs`) so this file never carries literal
//! tool-call markup.

use super::*;

const SEP: &str = "]<]minimax[>[";

/// Build one MiniMax native tool-call block exactly as the leak arrives:
/// `SEP` before every tag, values raw between tags. `drift_closer` closes the
/// LAST parameter with a `description` closer — the observed emission bug.
fn minimax_block(name: &str, params: &[(&str, &str)], drift_closer: bool) -> String {
    let mut s = String::from(SEP);
    s.push_str(&format!("\u{3c}invoke name=\"{name}\">"));
    for (i, (k, v)) in params.iter().enumerate() {
        s.push_str(SEP);
        s.push_str(&format!("\u{3c}{k}>{v}"));
        s.push_str(SEP);
        let closer = if drift_closer && i + 1 == params.len() {
            "description"
        } else {
            k
        };
        s.push_str(&format!("\u{3c}/{closer}>"));
    }
    s.push_str(SEP);
    s.push_str("\u{3c}/invoke>");
    s
}

fn shell_args(command: &str, purpose: &str) -> String {
    serde_json::json!({ "command": command, "purpose": purpose }).to_string()
}

fn tool_chunk(id: &str, name: &str, arguments: &str) -> StreamChunk {
    StreamChunk::ToolCall(serde_json::json!({
        "delta": {
            "tool_calls": [{
                "id": id,
                "function": { "name": name, "arguments": arguments }
            }]
        }
    }))
}

async fn run_messages(runtime: &AgentRuntime, input: &str) -> Vec<ChatMessage> {
    let sid = runtime.create_session().await;
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_clone = events.clone();
    let result = runtime
        .run_turn(sid.clone(), input, move |event| {
            events_clone.lock().unwrap().push(event);
            Ok(())
        })
        .await;
    assert!(
        result.is_ok(),
        "run_turn should complete: {:?}",
        result.err()
    );
    runtime
        .session(&sid)
        .await
        .expect("session exists")
        .chat_messages()
        .to_vec()
}

fn ran_commands(messages: &[ChatMessage]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|m| match m {
            ChatMessage::Tool { content, .. } => content.strip_prefix("ran: ").map(str::to_string),
            _ => None,
        })
        .collect()
}

/// Value: protects=the run's continuity — a text-only turn whose whole text is
/// leaked MiniMax call markup must execute that call and keep looping, not
/// close the run mid-investigation (the 20261230_083d7cee silent stop);
/// fails_when=the recovered call never runs or the loop ends before the
/// follow-up answer. why_new=the pure-markup text-only seam is new.
/// seam=text channel -> tool flow; no_claim=about prose+markup mixes.
#[tokio::test]
async fn pure_minimax_markup_text_turn_recovers_and_executes() {
    let leak = minimax_block(
        "Shell",
        &[
            ("command", "echo recovered"),
            ("purpose", "resume the investigation"),
        ],
        true,
    );
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        vec![
            StreamChunk::Text(leak),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
        vec![
            StreamChunk::Text("done".to_string()),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
    ])))
    .system_prompt("You are a careful assistant.")
    .register_tool(ShellLikeTool)
    .build()
    .expect("build runtime");

    let messages = run_messages(&runtime, "run the investigation").await;

    assert_eq!(
        ran_commands(&messages),
        vec!["echo recovered".to_string()],
        "the leaked call must be recovered and executed exactly once. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
    // The loop must have continued to the follow-up turn instead of ending.
    let continued = messages.iter().any(
        |m| matches!(m, ChatMessage::Assistant { content: Some(c), .. } if c.contains("done")),
    );
    assert!(
        continued,
        "the run must continue past the recovered call. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
    // The raw markup is not prose — it must not land in history as text.
    let leaked_to_history = messages.iter().any(|m| match m {
        ChatMessage::Assistant {
            content: Some(c), ..
        } => c.contains(SEP),
        _ => false,
    });
    assert!(
        !leaked_to_history,
        "markup must not be recorded as assistant prose. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
}

/// Value: protects=the approval-shaped fall-through — a pure-markup turn whose
/// block lacks required schema fields is not a complete call and must keep the
/// old end-of-answer behavior, never a half-built execution;
/// fails_when=the call executes without its required parameter (death-spiral
/// entry swapped from truncation to missing-argument) or the run errors.
/// why_new=the reject side of the recovery gate is new. seam=gate.
#[tokio::test]
async fn pure_markup_missing_required_field_falls_through() {
    let leak = minimax_block("Shell", &[("command", "echo half")], true);
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![vec![
        StreamChunk::Text(leak),
        StreamChunk::Stop {
            finish_reason: Some("stop".to_string()),
        },
    ]])))
    .system_prompt("You are a careful assistant.")
    .register_tool(ShellLikeTool)
    .build()
    .expect("build runtime");

    let messages = run_messages(&runtime, "run the investigation").await;

    assert!(
        ran_commands(&messages).is_empty(),
        "an incomplete leaked call must not execute. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
}

/// Value: protects=quotation — markup inside prose is the model showing the
/// format, not making a call; executing it would run whatever a paste carried;
/// fails_when=a quoted block runs. why_new=paste-quote safety for the new
/// seam. seam=gate; no_claim=about pure-markup turns.
#[tokio::test]
async fn prose_with_quoted_markup_is_not_executed() {
    let leak = minimax_block(
        "Shell",
        &[("command", "echo quoted"), ("purpose", "example")],
        true,
    );
    let text = format!("这个格式长这样：{leak} 看到了吗");
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![vec![
        StreamChunk::Text(text),
        StreamChunk::Stop {
            finish_reason: Some("stop".to_string()),
        },
    ]])))
    .system_prompt("You are a careful assistant.")
    .register_tool(ShellLikeTool)
    .build()
    .expect("build runtime");

    let messages = run_messages(&runtime, "这是什么格式").await;

    assert!(
        ran_commands(&messages).is_empty(),
        "quoted markup must never execute. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
}

/// Value: protects=the turn-7 shape of the same incident — one native call
/// plus one sibling call leaked as pure markup in one response: both are the
/// model's intent and both must run;
/// fails_when=the leaked sibling is silently dropped (the session's lost
/// v4.1.0 inventory call). why_new=the append side of the seam is new.
/// seam=batch assembly; no_claim=about prose+markup mixes.
#[tokio::test]
async fn leaked_extra_call_appended_to_native_batch() {
    let leak = minimax_block(
        "Shell",
        &[("command", "echo sibling"), ("purpose", "the dropped twin")],
        true,
    );
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        vec![
            StreamChunk::Text(leak),
            tool_chunk(
                "call_native_1",
                "Shell",
                &shell_args("echo native", "the converted twin"),
            ),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
        vec![
            StreamChunk::Text("done".to_string()),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
    ])))
    .system_prompt("You are a careful assistant.")
    .register_tool(ShellLikeTool)
    .build()
    .expect("build runtime");

    let messages = run_messages(&runtime, "run the investigation").await;

    let mut ran = ran_commands(&messages);
    ran.sort();
    assert_eq!(
        ran,
        vec!["echo native".to_string(), "echo sibling".to_string()],
        "native and leaked calls must both execute. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
}

/// Value: protects=single execution — dual-channel emission writes the SAME
/// call as native tool_call and as text markup (mimo v2.6-flash, session
/// 20260923_263149bf); the leaked copy must never run as a second call;
/// fails_when=the call executes twice. why_new=duplicate suppression for the
/// append seam. seam=batch assembly.
#[tokio::test]
async fn dual_channel_identical_call_not_duplicated() {
    let leak = minimax_block(
        "Shell",
        &[("command", "echo once"), ("purpose", "dual channel")],
        true,
    );
    let runtime = AgentBuilder::new(Arc::new(ScriptedProvider::new(vec![
        vec![
            StreamChunk::Text(leak),
            tool_chunk(
                "call_native_1",
                "Shell",
                &shell_args("echo once", "dual channel"),
            ),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
        vec![
            StreamChunk::Text("done".to_string()),
            StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            },
        ],
    ])))
    .system_prompt("You are a careful assistant.")
    .register_tool(ShellLikeTool)
    .build()
    .expect("build runtime");

    let messages = run_messages(&runtime, "run once").await;

    assert_eq!(
        ran_commands(&messages),
        vec!["echo once".to_string()],
        "the dual-channel call must execute exactly once. Messages: {:#?}",
        messages
            .iter()
            .map(|m| format!("{m:?}"))
            .collect::<Vec<_>>()
    );
}
