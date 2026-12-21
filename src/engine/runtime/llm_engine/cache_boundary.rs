//! Prompt-cache boundary: `cache_through` must name the last persistent
//! message, never a transient request-local tail (language anchor, late
//! code-check notice, budget reminder). An Anthropic breakpoint on a block
//! that disappears next call would miss the settled conversation prefix.

use super::*;

#[test]
fn cache_through_is_the_last_persistent_message() {
    let messages = vec![
        ChatMessage::system("sys"),
        ChatMessage::user("u"),
        ChatMessage::assistant("a"),
        ChatMessage::user_ephemeral("<reply-language>tail</reply-language>"),
    ];
    let req = build_chat_request(&messages, &[], None, None, false, None, true).unwrap();
    assert_eq!(
        req.cache_through,
        Some(2),
        "breakpoint must stay on the assistant, before the ephemeral tail"
    );
}

#[test]
fn trailing_ephemeral_system_tail_is_excluded_too() {
    let messages = vec![
        ChatMessage::system("sys"),
        ChatMessage::user("u"),
        ChatMessage::system_ephemeral("You have ~42000 tokens left"),
    ];
    let req = build_chat_request(&messages, &[], None, None, false, None, true).unwrap();
    assert_eq!(
        req.cache_through,
        Some(1),
        "reminder sits after the breakpoint"
    );
}

#[test]
fn no_ephemeral_tail_keeps_the_trailing_message() {
    let messages = vec![
        ChatMessage::system("sys"),
        ChatMessage::user("u"),
        ChatMessage::assistant("a"),
        ChatMessage::user("next"),
    ];
    let req = build_chat_request(&messages, &[], None, None, false, None, true).unwrap();
    assert_eq!(req.cache_through, Some(3));
}

#[test]
fn all_ephemeral_messages_fall_back_to_the_last_index() {
    let messages = vec![
        ChatMessage::user_ephemeral("a"),
        ChatMessage::user_ephemeral("b"),
    ];
    let req = build_chat_request(&messages, &[], None, None, false, None, true).unwrap();
    assert_eq!(req.cache_through, Some(1));
}
